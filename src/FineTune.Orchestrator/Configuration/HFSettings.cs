using System.ComponentModel.DataAnnotations;

namespace FineTune.Orchestrator.Configuration;

public class HFSettings : IValidatableObject
{
    public const string SectionName = nameof(HFSettings);

    public string BaseUrl { get; set; } = "https://huggingface.co";
    public string Token { get; set; } = string.Empty;
    public string DefaultRevision { get; set; } = "main";
    public int TimeoutSeconds { get; set; } = 30;

    public IEnumerable<ValidationResult> Validate(ValidationContext validationContext)
    {
        if (string.IsNullOrWhiteSpace(BaseUrl) ||
            !Uri.TryCreate(BaseUrl, UriKind.Absolute, out var uri) ||
            (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
        {
            yield return new ValidationResult(
                $"{SectionName}:{nameof(BaseUrl)} must be a valid absolute HTTP or HTTPS URL.",
                [nameof(BaseUrl)]);
        }

        if (string.IsNullOrWhiteSpace(Token))
        {
            yield return new ValidationResult(
                $"{SectionName}:{nameof(Token)} is required.",
                [nameof(Token)]);
        }

        if (string.IsNullOrWhiteSpace(DefaultRevision))
        {
            yield return new ValidationResult(
                $"{SectionName}:{nameof(DefaultRevision)} is required.",
                [nameof(DefaultRevision)]);
        }

        if (TimeoutSeconds <= 0)
        {
            yield return new ValidationResult(
                $"{SectionName}:{nameof(TimeoutSeconds)} must be greater than 0.",
                [nameof(TimeoutSeconds)]);
        }
    }
}
