package com.vectordb.controller;

import com.vectordb.model.SearchRequest;
import com.vectordb.model.VectorDocument;
import com.vectordb.service.EmbeddingService;
import com.vectordb.service.VectorStoreService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.*;

@RestController
@RequestMapping("/api")
public class VectorController {

    private final VectorStoreService vectorStore;
    private final EmbeddingService embeddingService;

    public VectorController(VectorStoreService vectorStore,
                            EmbeddingService embeddingService) {
        this.vectorStore = vectorStore;
        this.embeddingService = embeddingService;
    }

    /** Insert a single document with optional metadata */
    @PostMapping("/insert")
    public ResponseEntity<Map<String, Object>> insert(@RequestBody Map<String, Object> body) {
        String content = (String) body.get("content");

        if (content == null || content.isBlank()) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "content field is required"));
        }

        @SuppressWarnings("unchecked")
        Map<String, Object> metadata = (Map<String, Object>) body.getOrDefault("metadata", new HashMap<>());

        VectorDocument doc = vectorStore.insert(content, metadata);

        return ResponseEntity.ok(Map.of(
                "id",      doc.getId(),
                "content", doc.getContent(),
                "message", "Document inserted successfully",
                "vectorSize", embeddingService.getVectorSize()
        ));
    }

    /** Insert multiple documents in one call */
    @PostMapping("/insert-batch")
    public ResponseEntity<Map<String, Object>> insertBatch(
            @RequestBody List<Map<String, Object>> documents) {

        List<String> ids = new ArrayList<>();
        for (Map<String, Object> body : documents) {
            String content = (String) body.get("content");
            if (content == null || content.isBlank()) continue;

            @SuppressWarnings("unchecked")
            Map<String, Object> metadata = (Map<String, Object>) body.getOrDefault("metadata", new HashMap<>());
            VectorDocument doc = vectorStore.insert(content, metadata);
            ids.add(doc.getId());
        }

        return ResponseEntity.ok(Map.of(
                "inserted", ids.size(),
                "ids", ids
        ));
    }

    /** Semantic search — find top-K most similar documents */
    @PostMapping("/search")
    public ResponseEntity<Map<String, Object>> search(@RequestBody SearchRequest request) {
        if (request.getQuery() == null || request.getQuery().isBlank()) {
            return ResponseEntity.badRequest()
                    .body(Map.of("error", "query field is required"));
        }

        List<VectorDocument> results = vectorStore.search(request.getQuery(), request.getTopK());

        List<Map<String, Object>> formatted = results.stream().map(doc -> {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("id",       doc.getId());
            r.put("content",  doc.getContent());
            r.put("score",    Math.round(doc.getScore() * 10000.0) / 10000.0);
            r.put("metadata", doc.getMetadata());
            return r;
        }).toList();

        return ResponseEntity.ok(Map.of(
                "query",   request.getQuery(),
                "topK",    request.getTopK(),
                "results", formatted,
                "total",   vectorStore.size()
        ));
    }

    /** List all stored documents */
    @GetMapping("/all")
    public ResponseEntity<Map<String, Object>> findAll() {
        Collection<VectorDocument> docs = vectorStore.findAll();

        List<Map<String, Object>> list = docs.stream().map(doc -> Map.of(
                "id",       doc.getId(),
                "content",  doc.getContent(),
                "metadata", doc.getMetadata()
        )).toList();

        return ResponseEntity.ok(Map.of("documents", list, "count", list.size()));
    }

    /** Clear the entire vector store */
    @DeleteMapping("/clear")
    public ResponseEntity<Map<String, Object>> clear() {
        int count = vectorStore.size();
        vectorStore.clear();
        return ResponseEntity.ok(Map.of("message", "Store cleared", "deletedCount", count));
    }

    /** Health check — confirms the system is running */
    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        return ResponseEntity.ok(Map.of(
                "status",     "UP",
                "documents",  vectorStore.size(),
                "vectorSize", embeddingService.getVectorSize()
        ));
    }
}