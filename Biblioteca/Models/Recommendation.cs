namespace Biblioteca.Models;

public record Recommendation(string Title, float Score);

public record RecommendationsViewModel(int UserId, IReadOnlyList<Recommendation> Books);
