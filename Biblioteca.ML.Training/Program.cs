using Biblioteca.Models;
using Microsoft.ML;
using Microsoft.ML.Trainers;

var ml = new MLContext(seed: 1);
var data = ml.Data.LoadFromTextFile<BookRating>(
    Path.Combine(AppContext.BaseDirectory, "book-ratings.csv"), hasHeader: true, separatorChar: ',');
var split = ml.Data.TrainTestSplit(data, testFraction: 0.2, seed: 1);

var reference = TrainAndEvaluate(20, 16);
ml.Model.Save(reference, data.Schema, Path.Combine(AppContext.BaseDirectory, "BookRecommender.zip"));

if (args.Contains("--experiments"))
{
    TrainAndEvaluate(5, 4);
    TrainAndEvaluate(20, 4);
    TrainAndEvaluate(50, 16);
    TrainAndEvaluate(50, 64);
}

ITransformer TrainAndEvaluate(int iterations, int rank)
{
    var options = new MatrixFactorizationTrainer.Options
    {
        MatrixColumnIndexColumnName = "UserKey",
        MatrixRowIndexColumnName = "BookKey",
        LabelColumnName = "Label",
        NumberOfIterations = iterations,
        ApproximationRank = rank,
        NumberOfThreads = 1
    };
    var pipeline = ml.Transforms.Conversion.MapValueToKey("UserKey", nameof(BookRating.UserId))
        .Append(ml.Transforms.Conversion.MapValueToKey("BookKey", nameof(BookRating.BookId)))
        .Append(ml.Recommendation().Trainers.MatrixFactorization(options));

    var model = pipeline.Fit(split.TrainSet);
    var metrics = ml.Regression.Evaluate(model.Transform(split.TestSet));
    Console.WriteLine($"Iterații={iterations}, rank={rank}: RMSE={metrics.RootMeanSquaredError:F4}, R²={metrics.RSquared:F4}");
    return model;
}
