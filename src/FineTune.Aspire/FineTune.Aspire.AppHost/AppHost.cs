var builder = DistributedApplication.CreateBuilder(args);

var postgresUser = builder.AddParameter("postgres-user");
var postgresPassword = builder.AddParameter("postgres-password", secret: true);

var postgres = builder.AddPostgres("postgres", userName: postgresUser, password: postgresPassword)
    .WithDataVolume()
    .WithPgAdmin();

var finetuneDb = postgres.AddDatabase("finetune-db", databaseName: "finetune");

var migrator = builder.AddExecutable("migrator", "go", "../../FineTune.Migrator", "run", ".")
    .WithReference(finetuneDb)
    .WithEnvironment("DATABASE_URL", $"{finetuneDb.Resource.UriExpression}?sslmode=disable")
    .WaitFor(finetuneDb);


var hfToken = builder.AddParameterFromConfiguration("hf-token", "HF_TOKEN", secret:true);
var orchestrator = builder.AddProject<Projects.FineTune_Orchestrator>("orchestrator")
    .WithReference(finetuneDb)
    .WithEnvironment("DatabaseSettings__ConnectionString", finetuneDb)
    .WithEnvironment("HFSettings__Token", hfToken)
    .WaitFor(finetuneDb)
    .WaitForCompletion(migrator);

// var modelName = builder.AddParameter("model-name");
// var maxSeqLength = builder.AddParameter("max-seq-length");
// var loadIn4Bit = builder.AddParameter("load-in-4bit");
// var fastInference = builder.AddParameter("fast-inference");

// var finetune = builder.AddPythonApp("finetune", "../..", "src/FineTune.Worker/main.py")
//     .WithUv(install: false)
//     .WithEnvironment("MODEL_NAME", modelName)
//     .WithEnvironment("MAX_SEQ_LENGTH", maxSeqLength)
//     .WithEnvironment("LOAD_IN_4BIT", loadIn4Bit)
//     .WithEnvironment("FAST_INFERENCE", fastInference);

builder.Build().Run();
