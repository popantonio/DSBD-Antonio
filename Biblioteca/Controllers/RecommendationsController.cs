using Biblioteca.Models;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.ML;

namespace Biblioteca.Controllers;

public class RecommendationsController(
    LibraryContext db,
    PredictionEnginePool<BookRating, BookRatingPrediction> pool) : Controller
{
    public async Task<IActionResult> Index(int userId = 1, CancellationToken cancellationToken = default)
    {
        if (!ModelState.IsValid || userId < 1)
            return BadRequest("ID-ul cititorului trebuie să fie un număr întreg pozitiv.");

        var books = await db.Book.AsNoTracking()
            .Select(book => new { book.ID, book.Title })
            .OrderBy(book => book.ID)
            .ToListAsync(cancellationToken);

        var recommendations = books
            .Select(book => new Recommendation(book.Title,
                pool.Predict("BookRecommender", new BookRating { UserId = userId, BookId = book.ID }).Score))
            .Where(item => float.IsFinite(item.Score))
            .OrderByDescending(item => item.Score)
            .Take(5)
            .ToList();

        return View(new RecommendationsViewModel(userId, recommendations));
    }
}
