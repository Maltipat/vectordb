package com.vectordb.service;

import org.springframework.stereotype.Service;

import java.util.Arrays;

@Service
public class EmbeddingService {

    private static final int VECTOR_SIZE = 128;

    /**
     * Converts a text string into a normalized float[] embedding vector.
     * Uses character n-gram hashing to create a meaningful, deterministic vector.
     * Swap this implementation for a real embedding API (OpenAI, Cohere, etc.) in production.
     */
    public float[] embed(String text) {
        float[] vector = new float[VECTOR_SIZE];

        if (text == null || text.isEmpty()) {
            return vector;
        }

        String normalized = text.toLowerCase().trim();

        // Unigrams (single characters)
        for (char c : normalized.toCharArray()) {
            int idx = Math.abs(Character.hashCode(c)) % VECTOR_SIZE;
            vector[idx] += 1.0f;
        }

        // Bigrams (pairs of characters)
        for (int i = 0; i < normalized.length() - 1; i++) {
            String bigram = normalized.substring(i, i + 2);
            int idx = Math.abs(bigram.hashCode()) % VECTOR_SIZE;
            vector[idx] += 1.5f;
        }

        // Word-level hashing
        String[] words = normalized.split("\\s+");
        for (String word : words) {
            int idx = Math.abs(word.hashCode()) % VECTOR_SIZE;
            vector[idx] += 3.0f;
        }

        return normalize(vector);
    }

    /** L2-normalizes a vector so cosine similarity equals dot product. */
    private float[] normalize(float[] vector) {
        double magnitude = 0.0;
        for (float v : vector) {
            magnitude += v * v;
        }
        magnitude = Math.sqrt(magnitude);

        if (magnitude == 0) return vector;

        float[] normalized = Arrays.copyOf(vector, vector.length);
        for (int i = 0; i < normalized.length; i++) {
            normalized[i] /= (float) magnitude;
        }
        return normalized;
    }

    public int getVectorSize() {
        return VECTOR_SIZE;
    }
}