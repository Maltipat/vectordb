package com.vectordb.service;

import com.vectordb.model.VectorDocument;
import org.springframework.stereotype.Service;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

@Service
public class VectorStoreService {

    // Thread-safe in-memory store (replace with pgvector, Pinecone, Weaviate, etc.)
    private final Map<String, VectorDocument> store = new ConcurrentHashMap<>();

    private final EmbeddingService embeddingService;

    public VectorStoreService(EmbeddingService embeddingService) {
        this.embeddingService = embeddingService;
    }

    /** Insert a document: generate its embedding, then store it. */
    public VectorDocument insert(String content, Map<String, Object> metadata) {
        float[] embedding = embeddingService.embed(content);

        VectorDocument doc = VectorDocument.builder()
                .content(content)
                .embedding(embedding)
                .metadata(metadata != null ? metadata : new HashMap<>())
                .build();

        store.put(doc.getId(), doc);
        return doc;
    }

    /**
     * Semantic search: embed the query, then rank all stored documents
     * by cosine similarity and return the top-K.
     */
    public List<VectorDocument> search(String query, int topK) {
        float[] queryVector = embeddingService.embed(query);

        return store.values().stream()
                .map(doc -> {
                    double score = cosineSimilarity(queryVector, doc.getEmbedding());
                    // Return a copy with the score populated
                    VectorDocument result = VectorDocument.builder()
                            .id(doc.getId())
                            .content(doc.getContent())
                            .metadata(doc.getMetadata())
                            .embedding(doc.getEmbedding())
                            .score(score)
                            .build();
                    return result;
                })
                .sorted(Comparator.comparingDouble(VectorDocument::getScore).reversed())
                .limit(topK)
                .collect(Collectors.toList());
    }

    public Collection<VectorDocument> findAll() {
        return store.values();
    }

    public void clear() {
        store.clear();
    }

    public int size() {
        return store.size();
    }

    /** Cosine similarity between two float vectors. */
    private double cosineSimilarity(float[] a, float[] b) {
        if (a.length != b.length) return 0.0;

        double dot = 0, magA = 0, magB = 0;
        for (int i = 0; i < a.length; i++) {
            dot  += a[i] * b[i];
            magA += a[i] * a[i];
            magB += b[i] * b[i];
        }

        double denominator = Math.sqrt(magA) * Math.sqrt(magB);
        return denominator == 0 ? 0.0 : dot / denominator;
    }
}