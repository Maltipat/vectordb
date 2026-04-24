package com.vectordb.model;

import lombok.Data;

@Data
public class SearchRequest {
    private String query;      // natural language query
    private int topK = 5;      // number of results to return
}