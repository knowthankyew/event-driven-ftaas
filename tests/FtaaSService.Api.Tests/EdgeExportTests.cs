using System.Text.Json;
using FtaaSService.Api.Domain;
using FtaaSService.Api.Endpoints;
using FtaaSService.Api.Services;
using FtaaSService.Api.Storage;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Logging.Abstractions;

namespace FtaaSService.Api.Tests;

public class EdgeExportTests : IDisposable
{
    private readonly string _testDir;
    private readonly SqliteJobRepository _repository;
    private readonly IConfiguration _configuration;
    private readonly IFtaasTelemetry _telemetry;

    public EdgeExportTests()
    {
        _testDir = Path.Combine(Path.GetTempPath(), "ftaas_edge_test_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_testDir);

        _configuration = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["DATA_ROOT"] = _testDir
            })
            .Build();

        _repository = new SqliteJobRepository(_configuration, NullLogger<SqliteJobRepository>.Instance);
        _telemetry = new FtaasTelemetry(_configuration);
    }

    public void Dispose()
    {
        if (Directory.Exists(_testDir))
        {
            try { Directory.Delete(_testDir, true); }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException) { }
        }
    }

    [Theory]
    [InlineData("../../etc/passwd", false)]
    [InlineData("job;rm -rf /", false)]
    [InlineData("../job-1", false)]
    [InlineData("", false)]
    [InlineData("   ", false)]
    [InlineData("job-valid-123_abc", true)]
    [InlineData("2b743de541b04cff857d3c2f238b4cd6", true)]
    public void JobIdValidation_InvokesProductionValidator_RejectsPathTraversalAndSpecialChars(string jobId, bool expectedValid)
    {
        // Tests the real production validator on JobEndpoints directly
        bool isValid = JobEndpoints.IsValidJobId(jobId);
        Assert.Equal(expectedValid, isValid);
    }

    [Fact]
    public async Task GetEdgeExportStatus_ReturnsNotExported_WhenManifestDoesNotExist()
    {
        await _repository.InitializeAsync();

        var job = new FinetuneJob
        {
            Id = "job-edge-not-exported",
            JobName = "test-job",
            Status = JobStatus.Succeeded,
            BaseModel = "HuggingFaceTB/SmolLM2-135M",
            DatasetPath = "datasets/test.jsonl",
            DatasetHash = "hash123",
            HyperparametersJson = "{}",
            CreatedAt = DateTimeOffset.UtcNow,
            UpdatedAt = DateTimeOffset.UtcNow
        };
        await _repository.CreateAsync(job);

        var result = await JobEndpoints.GetEdgeExportStatusAsync(job.Id, _repository, _configuration, CancellationToken.None);
        Assert.NotNull(result);

        // Expect NotFound result with status NotExported and actionable message
        var notFoundResult = Assert.IsAssignableFrom<IStatusCodeHttpResult>(result);
        Assert.Equal(StatusCodes.Status404NotFound, notFoundResult.StatusCode);
        var notFoundValue = Assert.IsAssignableFrom<IValueHttpResult>(result);
        var notFoundPayload = JsonSerializer.SerializeToElement(notFoundValue.Value);
        Assert.Equal(job.Id, notFoundPayload.GetProperty("jobId").GetString());
        Assert.Equal("NotExported", notFoundPayload.GetProperty("status").GetString());
        Assert.Contains("POST", notFoundPayload.GetProperty("message").GetString(), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task GetEdgeExportStatus_ReturnsExportedWithManifest_WhenExportExistsOnDisk()
    {
        await _repository.InitializeAsync();

        var job = new FinetuneJob
        {
            Id = "job-edge-exported-ok",
            JobName = "lease-semantic-v1",
            Status = JobStatus.Succeeded,
            BaseModel = "HuggingFaceTB/SmolLM2-135M",
            DatasetPath = "datasets/job-edge-1.jsonl",
            DatasetHash = "hash123",
            HyperparametersJson = "{}",
            CreatedAt = DateTimeOffset.UtcNow,
            UpdatedAt = DateTimeOffset.UtcNow
        };
        await _repository.CreateAsync(job);

        // Prepare simulated edge_onnx artifacts
        var edgeDir = Path.Combine(_testDir, "artifacts", job.Id, "edge_onnx");
        Directory.CreateDirectory(edgeDir);

        var manifestObj = new
        {
            manifestSchemaVersion = 2,
            jobId = job.Id,
            modelName = "ftaas-edge-job-edge",
            baseModel = "HuggingFaceTB/SmolLM2-135M",
            architecture = "CausalLM",
            parameterCount = "135M",
            adapterSizeBytes = 1858776,
            onnxFileName = "model.onnx",
            onnxSizeBytes = 1024 * 500,
            quantization = "q4",
            contextLength = 2048,
            supportedExecutionProviders = new[] { "webgpu", "wasm" },
            chatTemplate = "smollm2",
            createdAt = DateTimeOffset.UtcNow.ToString("o"),
            zeroEgressInvariant = true,
            zeroEgressGuard = new { blockedAttempts = 0, localFilesOnlyEnforced = true }
        };

        var manifestJson = JsonSerializer.Serialize(manifestObj);
        var manifestPath = Path.Combine(edgeDir, "edge_model_manifest.json");
        await File.WriteAllTextAsync(manifestPath, manifestJson);

        // Invoke production endpoint handler and verify body + manifest fields
        var result = await JobEndpoints.GetEdgeExportStatusAsync(job.Id, _repository, _configuration, CancellationToken.None);
        var okResult = Assert.IsAssignableFrom<IStatusCodeHttpResult>(result);
        Assert.Equal(StatusCodes.Status200OK, okResult.StatusCode);

        var valueResult = Assert.IsAssignableFrom<IValueHttpResult>(result);
        var payload = JsonSerializer.SerializeToElement(valueResult.Value);
        Assert.Equal(job.Id, payload.GetProperty("jobId").GetString());
        Assert.Equal("Exported", payload.GetProperty("status").GetString());
        var returnedManifest = payload.GetProperty("manifest");
        Assert.Equal(job.Id, returnedManifest.GetProperty("jobId").GetString());
        Assert.Equal("model.onnx", returnedManifest.GetProperty("onnxFileName").GetString());
        Assert.True(returnedManifest.GetProperty("zeroEgressInvariant").GetBoolean());

        // Negative control: tampered manifest with zeroEgressInvariant=false must fail closed
        var tamperedJson = JsonSerializer.Serialize(new
        {
            manifestSchemaVersion = 2,
            jobId = job.Id,
            onnxFileName = "model.onnx",
            zeroEgressInvariant = false,
            zeroEgressGuard = new { blockedAttempts = 0 }
        });
        await File.WriteAllTextAsync(manifestPath, tamperedJson);
        var tamperedResult = await JobEndpoints.GetEdgeExportStatusAsync(job.Id, _repository, _configuration, CancellationToken.None);
        var tamperedStatus = Assert.IsAssignableFrom<IStatusCodeHttpResult>(tamperedResult);
        Assert.Equal(StatusCodes.Status500InternalServerError, tamperedStatus.StatusCode);
        var tamperedValue = Assert.IsAssignableFrom<IValueHttpResult>(tamperedResult);
        var tamperedPayload = JsonSerializer.SerializeToElement(tamperedValue.Value);
        Assert.Equal("Edge Zero-Egress Invariant Violation", tamperedPayload.GetProperty("title").GetString());
        Assert.Contains(job.Id, tamperedPayload.GetProperty("detail").GetString(), StringComparison.Ordinal);

        // Negative control: legacy unversioned manifest with hardcoded zeroEgressInvariant=true must fail closed
        var legacyJson = JsonSerializer.Serialize(new
        {
            jobId = job.Id,
            onnxFileName = "model.onnx",
            zeroEgressInvariant = true
        });
        await File.WriteAllTextAsync(manifestPath, legacyJson);
        var legacyResult = await JobEndpoints.GetEdgeExportStatusAsync(job.Id, _repository, _configuration, CancellationToken.None);
        var legacyStatus = Assert.IsAssignableFrom<IStatusCodeHttpResult>(legacyResult);
        Assert.Equal(StatusCodes.Status500InternalServerError, legacyStatus.StatusCode);

        // Negative control: schema v2 manifest reporting blocked egress attempts must fail closed
        var blockedJson = JsonSerializer.Serialize(new
        {
            manifestSchemaVersion = 2,
            jobId = job.Id,
            onnxFileName = "model.onnx",
            zeroEgressInvariant = true,
            zeroEgressGuard = new { blockedAttempts = 1 }
        });
        await File.WriteAllTextAsync(manifestPath, blockedJson);
        var blockedResult = await JobEndpoints.GetEdgeExportStatusAsync(job.Id, _repository, _configuration, CancellationToken.None);
        var blockedStatus = Assert.IsAssignableFrom<IStatusCodeHttpResult>(blockedResult);
        Assert.Equal(StatusCodes.Status500InternalServerError, blockedStatus.StatusCode);
    }

    [Fact]
    public async Task TriggerEdgeExport_RejectsNonSucceededJob_WithBadRequest()
    {
        await _repository.InitializeAsync();

        var queuedJob = new FinetuneJob
        {
            Id = "job-edge-still-training",
            JobName = "training-job",
            Status = JobStatus.Training,
            BaseModel = "HuggingFaceTB/SmolLM2-135M",
            DatasetPath = "datasets/job.jsonl",
            DatasetHash = "hash123",
            HyperparametersJson = "{}",
            CreatedAt = DateTimeOffset.UtcNow,
            UpdatedAt = DateTimeOffset.UtcNow
        };
        await _repository.CreateAsync(queuedJob);

        var result = await JobEndpoints.TriggerEdgeExportAsync(
            queuedJob.Id,
            _repository,
            _configuration,
            _telemetry,
            CancellationToken.None);

        var badRequestResult = Assert.IsAssignableFrom<IStatusCodeHttpResult>(result);
        Assert.Equal(StatusCodes.Status400BadRequest, badRequestResult.StatusCode);
        var badRequestValue = Assert.IsAssignableFrom<IValueHttpResult>(result);
        var badRequestPayload = JsonSerializer.SerializeToElement(badRequestValue.Value);
        var errMsg = badRequestPayload.GetProperty("error").GetString();
        Assert.Contains("Training", errMsg, StringComparison.Ordinal);
        Assert.Contains("Succeeded", errMsg, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TriggerEdgeExport_RejectsInvalidJobIdFormat_WithBadRequest()
    {
        var result = await JobEndpoints.TriggerEdgeExportAsync(
            "../../etc/passwd",
            _repository,
            _configuration,
            _telemetry,
            CancellationToken.None);

        var badRequestResult = Assert.IsAssignableFrom<IStatusCodeHttpResult>(result);
        Assert.Equal(StatusCodes.Status400BadRequest, badRequestResult.StatusCode);
        var badRequestValue = Assert.IsAssignableFrom<IValueHttpResult>(result);
        var badRequestPayload = JsonSerializer.SerializeToElement(badRequestValue.Value);
        Assert.Contains("Invalid job ID format", badRequestPayload.GetProperty("error").GetString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task TriggerEdgeExport_ReturnsExported_WhenExistingOnnxModelPresent()
    {
        await _repository.InitializeAsync();

        var job = new FinetuneJob
        {
            Id = "job-edge-cached-onnx",
            JobName = "cached-job",
            Status = JobStatus.Succeeded,
            BaseModel = "HuggingFaceTB/SmolLM2-135M",
            DatasetPath = "datasets/cached.jsonl",
            DatasetHash = "hash123",
            HyperparametersJson = "{}",
            CreatedAt = DateTimeOffset.UtcNow,
            UpdatedAt = DateTimeOffset.UtcNow
        };
        await _repository.CreateAsync(job);

        var edgeDir = Path.Combine(_testDir, "artifacts", job.Id, "edge_onnx");
        Directory.CreateDirectory(edgeDir);

        var manifestJson = JsonSerializer.Serialize(new
        {
            manifestSchemaVersion = 2,
            jobId = job.Id,
            quantization = "fp32",
            zeroEgressInvariant = true,
            zeroEgressGuard = new { blockedAttempts = 0, localFilesOnlyEnforced = true }
        });
        await File.WriteAllTextAsync(Path.Combine(edgeDir, "edge_model_manifest.json"), manifestJson);
        // Write mock model.onnx > 1024 bytes
        await File.WriteAllBytesAsync(Path.Combine(edgeDir, "model.onnx"), new byte[2048]);

        var noSpawnConfig = new ConfigurationBuilder()
            .AddInMemoryCollection(new Dictionary<string, string?>
            {
                ["DATA_ROOT"] = _testDir,
                ["PYTHON_EXE"] = "/nonexistent/python_must_not_be_spawned"
            })
            .Build();

        var result = await JobEndpoints.TriggerEdgeExportAsync(
            job.Id,
            _repository,
            noSpawnConfig,
            _telemetry,
            CancellationToken.None);

        var okResult = Assert.IsAssignableFrom<IStatusCodeHttpResult>(result);
        Assert.Equal(StatusCodes.Status200OK, okResult.StatusCode);

        var valueResult = Assert.IsAssignableFrom<IValueHttpResult>(result);
        var payload = JsonSerializer.SerializeToElement(valueResult.Value);
        Assert.Equal(job.Id, payload.GetProperty("jobId").GetString());
        Assert.Equal("Exported", payload.GetProperty("status").GetString());
        Assert.True(payload.GetProperty("manifest").GetProperty("zeroEgressInvariant").GetBoolean());

        // Negative control: cached manifest with zeroEgressInvariant=false must fail closed
        await File.WriteAllTextAsync(
            Path.Combine(edgeDir, "edge_model_manifest.json"),
            JsonSerializer.Serialize(new { jobId = job.Id, quantization = "fp32", zeroEgressInvariant = false }));
        var badCacheResult = await JobEndpoints.TriggerEdgeExportAsync(
            job.Id,
            _repository,
            noSpawnConfig,
            _telemetry,
            CancellationToken.None);
        var badStatus = Assert.IsAssignableFrom<IStatusCodeHttpResult>(badCacheResult);
        Assert.Equal(StatusCodes.Status500InternalServerError, badStatus.StatusCode);
        var badCacheValue = Assert.IsAssignableFrom<IValueHttpResult>(badCacheResult);
        var badCachePayload = JsonSerializer.SerializeToElement(badCacheValue.Value);
        Assert.Equal("Edge Zero-Egress Invariant Violation", badCachePayload.GetProperty("title").GetString());
        Assert.Contains(job.Id, badCachePayload.GetProperty("detail").GetString(), StringComparison.Ordinal);
    }
}
