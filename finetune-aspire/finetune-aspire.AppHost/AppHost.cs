var builder = DistributedApplication.CreateBuilder(args);

var modelName = builder.AddParameter("model-name", "unsloth/Phi-3.5-mini-instruct-bnb-4bit");
var maxSeqLength = builder.AddParameter("max-seq-length", "2048");
var loadIn4Bit = builder.AddParameter("load-in-4bit", "true");
var fastInference = builder.AddParameter("fast-inference", "false");

var finetune = builder.AddPythonApp("finetune", "../..", "src/finetune/main.py")
    .WithUv(install: false)
    .WithEnvironment("MODEL_NAME", modelName)
    .WithEnvironment("MAX_SEQ_LENGTH", maxSeqLength)
    .WithEnvironment("LOAD_IN_4BIT", loadIn4Bit)
    .WithEnvironment("FAST_INFERENCE", fastInference);

builder.Build().Run();










