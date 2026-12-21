/*
 * Copyright 2026 Ridlo Abelian. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0
 */
package com.google.ai.edge.examples.islamic_edge_assistant

import android.app.Activity
import android.os.Bundle
import android.widget.TextView

class MainActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val tv = TextView(this).apply {
            text = "Islamic Edge AI Assistant (LiteRT 2.4.1 + LiteRT-LM 0.21.0)"
            setPadding(32, 48, 32, 32)
        }
        setContentView(tv)
    }
}
