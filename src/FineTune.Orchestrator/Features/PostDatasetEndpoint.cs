using System.Text.Json;
using System.Text.Json.Serialization;
using FineTune.Orchestrator.Services.Repository;
using Wolverine.Http;

namespace FineTune.Orchestrator.Features;

public record ChatMessageDto(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content
);

public record DatasetExampleDto(
    [property: JsonPropertyName("messages")] IReadOnlyList<ChatMessageDto> Messages,
    [property: JsonPropertyName("metadata")] JsonElement? Metadata = null
);

public record PostDatasetRequest(
    string Name,
    string Version,
    string? Description,
    string TrainFilePath,
    string? ValidationFilePath = null,
    string? TestFilePath = null
);

public record PostDatasetResponse(
    Guid DatasetId,
    string Name,
    string Version,
    Dictionary<string, int> Counts
);

public static class PostDatasetEndpoint
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        PropertyNameCaseInsensitive = true
    };

    [WolverinePost("/dataset")]
    public static async Task<IResult> Post(
        PostDatasetRequest request,
        IRepositoryService repository,
        CancellationToken cancellationToken
    )
    {
        if (string.IsNullOrWhiteSpace(request.Name))
        {
            return Results.BadRequest("Name required");
        }

        if (string.IsNullOrWhiteSpace(request.Version))
        {
            return Results.BadRequest("Version required");
        }

        if (string.IsNullOrWhiteSpace(request.TrainFilePath))
        {
            return Results.BadRequest("TrainFilePath required");
        }

        IReadOnlyList<ParsedDatasetExample> trainExamples;
        IReadOnlyList<ParsedDatasetExample> validationExamples = [];
        IReadOnlyList<ParsedDatasetExample> testExamples = [];

        try
        {
            trainExamples = await LoadSplitFromFileAsync(request.TrainFilePath, "train", cancellationToken);
            if (trainExamples.Count == 0)
            {
                return Results.BadRequest("No Training data provided");
            }

            if (!string.IsNullOrWhiteSpace(request.ValidationFilePath))
            {
                validationExamples = await LoadSplitFromFileAsync(
                    request.ValidationFilePath,
                    "validation",
                    cancellationToken);
            }

            if (!string.IsNullOrWhiteSpace(request.TestFilePath))
            {
                testExamples = await LoadSplitFromFileAsync(
                    request.TestFilePath,
                    "test",
                    cancellationToken);
            }
        }
        catch (FileNotFoundException ex)
        {
            return Results.BadRequest(ex.Message);
        }
        catch (FormatException ex)
        {
            return Results.BadRequest(ex.Message);
        }

        try
        {
            var result = await repository.CreateDatasetAsync(
                new CreateDatasetCommand(
                    Name: request.Name.Trim(),
                    Version: request.Version.Trim(),
                    Description: string.IsNullOrWhiteSpace(request.Description) ? null : request.Description.Trim(),
                    Train: trainExamples,
                    Validation: validationExamples,
                    Test: testExamples),
                cancellationToken);

            return Results.Created(
                $"/dataset/{result.DatasetId}",
                new PostDatasetResponse(
                    result.DatasetId,
                    result.Name,
                    result.Version,
                    result.Counts));
        }
        catch (DatasetConflictException ex)
        {
            return Results.Conflict(new
            {
                error = ex.Message,
                datasetId = ex.ExistingDatasetId,
                name = ex.DatasetName,
                version = ex.Version
            });
        }
    }

    private static async Task<IReadOnlyList<ParsedDatasetExample>> LoadSplitFromFileAsync(
        string filePath,
        string splitName,
        CancellationToken cancellationToken)
    {
        var resolvedPath = ResolveFilePath(filePath, splitName);

        await using FileStream stream = File.OpenRead(resolvedPath);

        List<DatasetExampleDto> rawExamples;
        if (resolvedPath.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase))
        {
            rawExamples = await DeserializeJsonLinesAsync(stream, splitName, cancellationToken);
        }
        else
        {
            try
            {
                rawExamples = await JsonSerializer.DeserializeAsync<List<DatasetExampleDto>>(
                                  stream,
                                  JsonOptions,
                                  cancellationToken)
                              ?? [];
            }
            catch (JsonException ex)
            {
                throw new FormatException($"Invalid JSON in '{splitName}' file '{filePath}': {ex.Message}");
            }
        }

        var parsed = new List<ParsedDatasetExample>(rawExamples.Count);
        for (var i = 0; i < rawExamples.Count; i++)
        {
            var item = rawExamples[i];
            if (item?.Messages is not { Count: > 0 })
            {
                throw new FormatException(
                    $"Example {i} in '{splitName}' must contain a non-empty 'messages' array.");
            }

            foreach (var msg in item.Messages)
            {
                if (string.IsNullOrWhiteSpace(msg.Role) || msg.Content is null)
                {
                    throw new FormatException(
                        $"Example {i} in '{splitName}' contains a message missing 'role' or 'content'.");
                }
            }

            string metadataJson;
            if (item.Metadata is null || item.Metadata.Value.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
            {
                metadataJson = "{}";
            }
            else if (item.Metadata.Value.ValueKind == JsonValueKind.Object)
            {
                metadataJson = item.Metadata.Value.GetRawText();
            }
            else
            {
                throw new FormatException(
                    $"Example {i} in '{splitName}' has invalid 'metadata'; expected a JSON object.");
            }

            var messagesJson = JsonSerializer.Serialize(item.Messages, JsonOptions);
            parsed.Add(new ParsedDatasetExample(messagesJson, metadataJson));
        }

        return parsed;
    }

    private static async Task<List<DatasetExampleDto>> DeserializeJsonLinesAsync(
        FileStream stream,
        string splitName,
        CancellationToken cancellationToken)
    {
        var items = new List<DatasetExampleDto>();
        using var reader = new StreamReader(stream);

        var lineNumber = 0;
        while (await reader.ReadLineAsync(cancellationToken) is { } line)
        {
            lineNumber++;
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            try
            {
                var example = JsonSerializer.Deserialize<DatasetExampleDto>(line, JsonOptions);
                if (example is null)
                {
                    throw new FormatException($"Line {lineNumber} in '{splitName}' deserialized to null.");
                }

                items.Add(example);
            }
            catch (JsonException ex)
            {
                throw new FormatException(
                    $"Invalid JSON on line {lineNumber} of '{splitName}': {ex.Message}");
            }
        }

        return items;
    }

    private static string ResolveFilePath(string filePath, string splitName)
    {
        var trimmed = filePath.Trim();
        if (Path.IsPathRooted(trimmed))
        {
            if (File.Exists(trimmed))
            {
                return trimmed;
            }

            throw new FileNotFoundException($"'{splitName}' dataset file was not found at '{trimmed}'.");
        }

        var fromCurrentDir = Path.GetFullPath(trimmed);
        if (File.Exists(fromCurrentDir))
        {
            return fromCurrentDir;
        }

        var repoRootCandidate = Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(), "..", "..", trimmed));
        if (File.Exists(repoRootCandidate))
        {
            return repoRootCandidate;
        }

        throw new FileNotFoundException($"'{splitName}' dataset file was not found at '{trimmed}'.");
    }
}
