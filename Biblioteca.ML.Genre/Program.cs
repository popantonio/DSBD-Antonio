using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;

var modelPath = Path.Combine(AppContext.BaseDirectory, "GenreClassifier.zip");
var ml = new MLContext(seed: 1);
if (args is ["--predict", var description])
{
    var classifier = ml.Model.Load(modelPath, out _);
    var engine = ml.Model.CreatePredictionEngine<BookText, GenrePrediction>(classifier);
    Console.WriteLine(engine.Predict(new BookText { Description = description }).Genre);
    return;
}

var data = ml.Data.LoadFromTextFile<BookText>(
    Path.Combine(AppContext.BaseDirectory, "book-descriptions.csv"),
    hasHeader: true, separatorChar: ',', allowQuoting: true);
var split = ml.Data.TrainTestSplit(data, testFraction: 0.2, seed: 1);
var reference = Train(split.TrainSet);
Evaluate("E1", reference, split.TestSet);
ml.Model.Save(reference, data.Schema, modelPath);

if (args.Contains("--experiments"))
{
    Evaluate("E2", Train(split.TrainSet, useLbfgs: true), split.TestSet);
    try
    {
        Train(split.TrainSet, useTextFeatures: false);
    }
    catch (ArgumentException ex) when (ex.Message.Contains("Features", StringComparison.Ordinal))
    {
        Console.WriteLine($"E3: {ex.Message}");
    }

    var small = ml.Data.TrainTestSplit(data, testFraction: 0.9, seed: 1);
    Evaluate("E4", Train(small.TrainSet), small.TestSet);
    Evaluate("E5", reference, split.TrainSet);
}

ITransformer Train(IDataView trainingData, bool useLbfgs = false, bool useTextFeatures = true)
{
    var context = new MLContext(seed: 1);
    IEstimator<ITransformer> pipeline = context.Transforms.Conversion.MapValueToKey("Label", nameof(BookText.Genre));
    if (useTextFeatures)
        pipeline = pipeline.Append(context.Transforms.Text.FeaturizeText("Features", nameof(BookText.Description)));

    IEstimator<ITransformer> trainer = useLbfgs
        ? context.MulticlassClassification.Trainers.LbfgsMaximumEntropy(
            new LbfgsMaximumEntropyMulticlassTrainer.Options { NumberOfThreads = 1 })
        : context.MulticlassClassification.Trainers.SdcaMaximumEntropy(
            new SdcaMaximumEntropyMulticlassTrainer.Options { NumberOfThreads = 1 });

    // Evaluatorul folosește cheia PredictedLabel, iar aplicația afișează genul ca text.
    return pipeline.Append(trainer)
        .Append(context.Transforms.Conversion.MapKeyToValue("PredictedGenre", "PredictedLabel"))
        .Fit(trainingData);
}

void Evaluate(string experiment, ITransformer model, IDataView evaluationData)
{
    var predictions = model.Transform(evaluationData);
    var metrics = ml.MulticlassClassification.Evaluate(predictions);
    Console.WriteLine($"{experiment}: MicroAccuracy={metrics.MicroAccuracy:P2}, MacroAccuracy={metrics.MacroAccuracy:P2}");
    Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());
}

public class BookText
{
    [LoadColumn(0)] public string Description { get; set; } = "";
    [LoadColumn(1)] public string Genre { get; set; } = "";
}

public class GenrePrediction
{
    [ColumnName("PredictedGenre")] public string Genre { get; set; } = "";
    public float[] Score { get; set; } = [];
}
