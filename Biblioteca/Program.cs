using System.ComponentModel.DataAnnotations;
using Biblioteca.Api;
using Biblioteca.Data;
using Biblioteca.Models;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.ML;
using OllamaSharp;
using Scalar.AspNetCore;

var builder = WebApplication.CreateBuilder(args);

var connectionString = builder.Configuration.GetConnectionString("LibraryContext")
    ?? throw new InvalidOperationException("Connection string 'LibraryContext' not found.");

builder.Services.AddDbContext<LibraryContext>(options =>
    options.UseSqlServer(connectionString));

builder.Services.AddControllersWithViews();
builder.Services.AddPredictionEnginePool<BookRating, BookRatingPrediction>()
    .FromFile(modelName: "BookRecommender",
        filePath: Path.Combine(AppContext.BaseDirectory, "MLModels", "BookRecommender.zip"),
        watchForChanges: true);
builder.Services.AddValidation();
builder.Services.AddOpenApi();
builder.Services.AddChatClient(_ => new OllamaApiClient(
    new Uri(builder.Configuration["Ollama:Url"] ?? "http://localhost:11434"),
    builder.Configuration["Ollama:Model"] ?? "llama3.2"));

var app = builder.Build();

using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<LibraryContext>();
    db.Database.Migrate();
    LibrarySeed.Seed(db);
}

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
    app.MapScalarApiReference();
}
else
{
    app.UseExceptionHandler("/Home/Error");
    app.UseHsts();
}

app.UseHttpsRedirection();
app.UseRouting();

app.UseAuthorization();

app.MapStaticAssets();
app.MapControllers();
app.MapLibraryApi();

app.MapPost("/api/v2/books/{id:int}/pitch", async Task<Results<Ok<BookPitchDto>, NotFound>> (
    int id, LibraryContext db, IChatClient ai, CancellationToken cancellationToken) =>
{
    var book = await db.Book.AsNoTracking()
        .Include(book => book.Author)
        .Include(book => book.Genre)
        .FirstOrDefaultAsync(book => book.ID == id, cancellationToken);
    if (book is null)
        return TypedResults.NotFound();

    ChatMessage[] messages =
    [
        new(ChatRole.System, "Ești bibliotecar. Răspunde în română, în cel mult 2 propoziții."),
        new(ChatRole.User, $"Recomandă „{book.Title}” de {book.Author?.FullName} " +
                           $"({book.Genre?.Name}). Descriere: {book.Description}")
    ];
    var response = await ai.GetResponseAsync(messages, cancellationToken: cancellationToken);
    return TypedResults.Ok(new BookPitchDto(book.Title, response.Text));
});

app.MapGet("/api/v2/ask", async ([Required] string q, IChatClient ai, CancellationToken cancellationToken) =>
    (await ai.GetResponseAsync(q, cancellationToken: cancellationToken)).Text);

app.MapControllerRoute(
    name: "start",
    pattern: "start",
    defaults: new { controller = "Home", action = "Index" });

app.MapControllerRoute(
    name: "default",
    pattern: "{controller=Home}/{action=Index}/{id?}")
    .WithStaticAssets();

app.Run();

public record BookPitchDto(string Title, string Pitch);
