package com.vectordb.model;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.Map;
import java.util.UUID;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class VectorDocument {

    @Builder.Default
    private String id = UUID.randomUUID().toString();

    private String content;          // original text
    private float[] embedding;       // vector representation
    private Map<String, Object> metadata;

    // Transient score field — used only in search results
    private double score;
}