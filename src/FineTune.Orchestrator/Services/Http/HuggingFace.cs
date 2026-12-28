using System.Net;
using System.Text.Json;
using System.Text.RegularExpressions;
using FineTune.Orchestrator.Configuration;
using Microsoft.Extensions.Options;

namespace FineTune.Orchestrator.Services.Http;

public record HuggingFaceTemplateResult(
    string BaseModel,
    string ChatTemplate,
    string? SourceRevision,
    string TokenizerConfigJson
);

public sealed class HuggingFaceException : Exception
{
    public HttpStatusCode StatusCode { get; }

    public HuggingFaceException(HttpStatusCode statusCode, string message, Exception? innerException = null)
        : base(message, innerException)
    {
        StatusCode = statusCode;
    }
}

public interface IHuggingFace
{
    Task<HuggingFaceTemplateResult> DownloadModelTemplateAsync(
        string modelName,
        string? revision = null,
        CancellationToken cancellationToken = default);
}

public partial class HuggingFace : IHuggingFace
{
    private static readonly string[] TrackedSpecialTokenFields =
    [
        "bos_token",
        "eos_token",
        "pad_token",
        "unk_token",
        "eot_token",
        "sot_token",
        "think_token"
    ];

    private static readonly string[] TrackedMetadataStringFields =
    [
        "tokenizer_class",
        "processor_class",
        "padding_side"
    ];

    private readonly IHttpClientFactory _httpClientFactory;
    private readonly HFSettings _settings;

    public HuggingFace(IHttpClientFactory httpClientFactory, IOptions<HFSettings> options)
    {
        _httpClientFactory = httpClientFactory;
        _settings = options.Value;
    }

    public async Task<HuggingFaceTemplateResult> DownloadModelTemplateAsync(
        string modelName,
        string? revision = null,
        CancellationToken cancellationToken = default)
    {
        var normalizedModel = NormalizeAndValidateModelName(modelName);
        var effectiveRevision = NormalizeAndValidateRevision(
            string.IsNullOrWhiteSpace(revision) ? _settings.DefaultRevision : revision);

        var escapedModelPath = EscapePathSegments(normalizedModel);
        var escapedRevision = EscapePathSegments(effectiveRevision);
        var resolvePrefix = $"{escapedModelPath}/resolve/{escapedRevision}";

        var client = _httpClientFactory.CreateClient(nameof(HuggingFace));

        var jinjaTask = FetchFileAsync(client, $"{resolvePrefix}/chat_template.jinja", normalizedModel, cancellationToken);
        var configTask = FetchFileAsync(client, $"{resolvePrefix}/tokenizer_config.json", normalizedModel, cancellationToken);

        await Task.WhenAll(jinjaTask, configTask);

        var jinjaResponse = await jinjaTask;
        var configResponse = await configTask;

        if (!jinjaResponse.Exists && !configResponse.Exists)
        {
            throw new HuggingFaceException(
                HttpStatusCode.NotFound,
                $"Model '{normalizedModel}' (revision '{effectiveRevision}') was not found on Hugging Face Hub.");
        }

        string? embeddedTemplate = null;
        var tokenizerConfigJson = "{}";

        if (configResponse.Exists && !string.IsNullOrWhiteSpace(configResponse.Content))
        {
            (tokenizerConfigJson, embeddedTemplate) = ParseTokenizerConfig(configResponse.Content, normalizedModel);
        }

        var chatTemplate = !string.IsNullOrWhiteSpace(jinjaResponse.Content)
            ? jinjaResponse.Content
            : embeddedTemplate;

        var sourceRevision = jinjaResponse.CommitRevision
            ?? configResponse.CommitRevision
            ?? effectiveRevision;

        if (string.IsNullOrWhiteSpace(chatTemplate))
        {
            var jsonFallback = await FetchFileAsync(
                client,
                $"{resolvePrefix}/chat_template.json",
                normalizedModel,
                cancellationToken);

            if (jsonFallback.Exists && !string.IsNullOrWhiteSpace(jsonFallback.Content))
            {
                chatTemplate = ParseChatTemplateJsonFile(jsonFallback.Content, normalizedModel);
                sourceRevision = jsonFallback.CommitRevision ?? sourceRevision;
            }
        }

        if (string.IsNullOrWhiteSpace(chatTemplate))
        {
            throw new HuggingFaceException(
                HttpStatusCode.UnprocessableEntity,
                $"Model '{normalizedModel}' exists on Hugging Face Hub, but does not publish a chat_template (checked chat_template.jinja, tokenizer_config.json, and chat_template.json). Upload a custom template via POST /templates first.");
        }

        return new HuggingFaceTemplateResult(
            normalizedModel,
            chatTemplate,
            sourceRevision,
            tokenizerConfigJson);
    }

    private static async Task<FetchedFile> FetchFileAsync(
        HttpClient client,
        string relativePath,
        string modelName,
        CancellationToken cancellationToken)
    {
        using var response = await client.GetAsync(relativePath, cancellationToken);

        if (response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden)
        {
            throw new HuggingFaceException(
                response.StatusCode,
                $"Access denied ({(int)response.StatusCode}) when fetching '{relativePath}' for model '{modelName}'. Configure HFSettings:Token (or HF_TOKEN) and ensure gated model terms are accepted on Hugging Face.");
        }

        if (response.StatusCode == HttpStatusCode.NotFound)
        {
            return FetchedFile.NotFound;
        }

        if (!response.IsSuccessStatusCode)
        {
            throw new HuggingFaceException(
                response.StatusCode,
                $"Hugging Face Hub returned HTTP {(int)response.StatusCode} while fetching '{relativePath}' for model '{modelName}'.");
        }

        var content = await response.Content.ReadAsStringAsync(cancellationToken);
        var commitRevision = ExtractCommitRevision(response);

        return new FetchedFile(true, content, commitRevision);
    }

    private static string? ExtractCommitRevision(HttpResponseMessage response)
    {
        if (response.Headers.TryGetValues("X-Repo-Commit", out var commits))
        {
            var commit = commits.FirstOrDefault(v => !string.IsNullOrWhiteSpace(v));
            if (!string.IsNullOrWhiteSpace(commit))
            {
                return commit.Trim();
            }
        }

        var etag = response.Headers.ETag?.Tag;
        return string.IsNullOrWhiteSpace(etag) ? null : etag.Trim('"');
    }

    private static (string NormalizedMetadataJson, string? EmbeddedChatTemplate) ParseTokenizerConfig(
        string rawJson,
        string modelName)
    {
        try
        {
            using var doc = JsonDocument.Parse(rawJson);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                return ("{}", null);
            }

            string? chatTemplate = null;
            if (root.TryGetProperty("chat_template", out var templateElement))
            {
                chatTemplate = ExtractChatTemplateElement(templateElement);
            }

            var extracted = new Dictionary<string, string?>(StringComparer.Ordinal);

            foreach (var tokenField in TrackedSpecialTokenFields)
            {
                if (root.TryGetProperty(tokenField, out var tokenElement))
                {
                    var tokenValue = ExtractTokenContent(tokenElement);
                    if (!string.IsNullOrEmpty(tokenValue))
                    {
                        extracted[tokenField] = tokenValue;
                    }
                }
            }

            foreach (var metaField in TrackedMetadataStringFields)
            {
                if (root.TryGetProperty(metaField, out var metaElement) &&
                    metaElement.ValueKind == JsonValueKind.String)
                {
                    var value = metaElement.GetString();
                    if (!string.IsNullOrWhiteSpace(value))
                    {
                        extracted[metaField] = value;
                    }
                }
            }

            var metadataJson = JsonSerializer.Serialize(extracted);
            return (metadataJson, chatTemplate);
        }
        catch (JsonException ex)
        {
            throw new HuggingFaceException(
                HttpStatusCode.BadGateway,
                $"Failed to parse tokenizer_config.json returned by Hugging Face for model '{modelName}'.",
                ex);
        }
    }

    private static string? ParseChatTemplateJsonFile(string rawJson, string modelName)
    {
        try
        {
            using var doc = JsonDocument.Parse(rawJson);
            var root = doc.RootElement;

            if (root.ValueKind == JsonValueKind.Object &&
                root.TryGetProperty("chat_template", out var nested))
            {
                return ExtractChatTemplateElement(nested);
            }

            return ExtractChatTemplateElement(root);
        }
        catch (JsonException ex)
        {
            throw new HuggingFaceException(
                HttpStatusCode.BadGateway,
                $"Failed to parse chat_template.json returned by Hugging Face for model '{modelName}'.",
                ex);
        }
    }

    private static string? ExtractChatTemplateElement(JsonElement element)
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.String:
                return element.GetString();

            case JsonValueKind.Array:
            {
                string? firstTemplate = null;
                foreach (var item in element.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object ||
                        !item.TryGetProperty("template", out var tplEl) ||
                        tplEl.ValueKind != JsonValueKind.String)
                    {
                        continue;
                    }

                    var tpl = tplEl.GetString();
                    if (string.IsNullOrWhiteSpace(tpl))
                    {
                        continue;
                    }

                    firstTemplate ??= tpl;

                    if (item.TryGetProperty("name", out var nameEl) &&
                        nameEl.ValueKind == JsonValueKind.String &&
                        string.Equals(nameEl.GetString(), "default", StringComparison.OrdinalIgnoreCase))
                    {
                        return tpl;
                    }
                }

                return firstTemplate;
            }

            case JsonValueKind.Object:
            {
                if (element.TryGetProperty("default", out var defaultEl) &&
                    defaultEl.ValueKind == JsonValueKind.String &&
                    !string.IsNullOrWhiteSpace(defaultEl.GetString()))
                {
                    return defaultEl.GetString();
                }

                foreach (var prop in element.EnumerateObject())
                {
                    if (prop.Value.ValueKind == JsonValueKind.String &&
                        !string.IsNullOrWhiteSpace(prop.Value.GetString()))
                    {
                        return prop.Value.GetString();
                    }
                }

                return null;
            }

            default:
                return null;
        }
    }

    private static string? ExtractTokenContent(JsonElement element)
    {
        if (element.ValueKind == JsonValueKind.String)
        {
            return element.GetString();
        }

        if (element.ValueKind == JsonValueKind.Object &&
            element.TryGetProperty("content", out var contentElement) &&
            contentElement.ValueKind == JsonValueKind.String)
        {
            return contentElement.GetString();
        }

        return null;
    }

    private static string NormalizeAndValidateModelName(string modelName)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            throw new ArgumentException("Model name cannot be empty.", nameof(modelName));
        }

        var trimmed = modelName.Trim();
        var segments = trimmed.Split('/');
        if (segments.Length is < 1 or > 2)
        {
            throw new ArgumentException(
                $"Invalid Hugging Face model identifier '{modelName}'. Expected 'owner/repo' or 'repo'.",
                nameof(modelName));
        }

        foreach (var segment in segments)
        {
            if (segment is "." or ".." || !RepoSegmentRegex().IsMatch(segment))
            {
                throw new ArgumentException(
                    $"Invalid Hugging Face model identifier '{modelName}'.",
                    nameof(modelName));
            }
        }

        return trimmed;
    }

    private static string NormalizeAndValidateRevision(string? revision)
    {
        var trimmed = string.IsNullOrWhiteSpace(revision) ? "main" : revision.Trim();
        var segments = trimmed.Split('/');

        foreach (var segment in segments)
        {
            if (string.IsNullOrEmpty(segment) || segment is "." or ".." || !RepoSegmentRegex().IsMatch(segment))
            {
                throw new ArgumentException(
                    $"Invalid Hugging Face revision '{revision}'.",
                    nameof(revision));
            }
        }

        return trimmed;
    }

    private static string EscapePathSegments(string path) =>
        string.Join('/', path.Split('/').Select(Uri.EscapeDataString));

    [GeneratedRegex("^[A-Za-z0-9][A-Za-z0-9._-]*$", RegexOptions.CultureInvariant)]
    private static partial Regex RepoSegmentRegex();

    private readonly record struct FetchedFile(bool Exists, string? Content, string? CommitRevision)
    {
        public static readonly FetchedFile NotFound = new(false, null, null);
    }
}
