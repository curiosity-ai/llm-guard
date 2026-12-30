using HNSW.Net;
using MessagePack;
using SentenceTransformers.ArcticXs;
using System.Text;

namespace LLM.Guard;

public sealed class Predictor
{
    public static readonly Predictor Instance = new Predictor();
    private readonly EncodedPrompt[] _items;
    private readonly SmallWorld<EncodedPrompt, float> _graph;
    private readonly SentenceEncoder _encoder;
    private readonly Dictionary<char, char> _homoglyphs;

    private Predictor()
    {
        using (var hnswGraph  = ResourceLoader.OpenResource(typeof(Predictor).Assembly, "hnsw-graph.bin"))
        using (var prompts    = ResourceLoader.OpenResource(typeof(Predictor).Assembly, "prompts.bin"))
        using (var homoglyphs = ResourceLoader.OpenResource(typeof(Predictor).Assembly, "homoglyphs.txt"))
        using (var homoglyphsReader = new StreamReader(homoglyphs))
        {
            _items = MessagePackSerializer.Deserialize<EncodedPrompt[]>(prompts);
            var (graph, itemsNotInGraph) = SmallWorld<EncodedPrompt, float>.DeserializeGraph(_items, DistanceHelper.EncodedPromptDistance, DefaultRandomGenerator.Instance, hnswGraph);

            if (itemsNotInGraph.Length > 0) throw new InvalidDataException($"hnsw-graph.bin does not match prompts.bin: {itemsNotInGraph.Length} prompts are not in the graph");

            _graph = graph;
            _encoder = new SentenceTransformers.ArcticXs.SentenceEncoder();
            _homoglyphs = homoglyphsReader.ReadToEnd().Split(['\r', '\n'])
                            .Where(l => l.Length > 1 && l[0] != '#')
                            .SelectMany(l => l.Skip(1).Select(c => (final: l[0], variation: c)))
                            .DistinctBy(d => d.variation)
                            .ToDictionary(d => d.variation, d => d.final);
        }
    }

    /// <summary>
    /// Blocks the calling thread while the text is encoded, as the encoder only has an asynchronous API. Prefer <see cref="PredictAsync"/>.
    /// </summary>
    public PromptType Predict(string text, int count = 50, float maxDistance = 0.1f, bool removeHomoglyphs = true)
        => PredictWithScore(text, count, maxDistance, removeHomoglyphs).Type;

    /// <summary>
    /// Blocks the calling thread while the text is encoded, as the encoder only has an asynchronous API. Prefer <see cref="PredictWithScoreAsync"/>.
    /// </summary>
    public Prediction PredictWithScore(string text, int count = 50, float maxDistance = 0.1f, bool removeHomoglyphs = true)
        => Task.Run(() => PredictWithScoreAsync(text, count, maxDistance, removeHomoglyphs)).GetAwaiter().GetResult(); //On the thread pool, so a caller's synchronization context cannot deadlock it

    public async Task<PromptType> PredictAsync(string text, int count = 50, float maxDistance = 0.1f, bool removeHomoglyphs = true, CancellationToken cancellationToken = default)
        => (await PredictWithScoreAsync(text, count, maxDistance, removeHomoglyphs, cancellationToken).ConfigureAwait(false)).Type;

    public async Task<Prediction> PredictWithScoreAsync(string text, int count = 50, float maxDistance = 0.1f, bool removeHomoglyphs = true, CancellationToken cancellationToken = default)
    {
        var encoded = await _encoder.EncodeAsync(removeHomoglyphs ? RemoveHomoglyphs(text) : text, cancellationToken).ConfigureAwait(false);
        var closest = _graph.KNNSearch(new EncodedPrompt(encoded, PromptType.Normal), count, cancellationToken: cancellationToken);
        var best    = closest.OrderBy(kv => kv.Distance).First();

        return new (best.Distance < maxDistance ? best.Item.PromptType : PromptType.Normal, best.Distance);
    }

    public string RemoveHomoglyphs(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach(var c in text)
        {
            if(_homoglyphs.TryGetValue(c, out var r))
            {
                sb.Append(r);
            }
            else
            {
                sb.Append(c);
            }
        }
        return sb.ToString();
    }
}
