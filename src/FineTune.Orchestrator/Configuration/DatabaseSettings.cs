namespace FineTune.Orchestrator.Configuration;

public record DatabaseSettings
{
    public const string SectionName = nameof(DatabaseSettings);

    public string ConnectionString { get; set; } = string.Empty;
}
