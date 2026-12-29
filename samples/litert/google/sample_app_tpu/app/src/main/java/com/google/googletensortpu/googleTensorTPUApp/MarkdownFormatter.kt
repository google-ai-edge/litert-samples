/*
 * Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.googletensortpu.googleTensorTPUApp

import android.graphics.Typeface
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.text.style.LeadingMarginSpan
import android.text.style.QuoteSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StrikethroughSpan
import android.text.style.StyleSpan
import android.text.style.SubscriptSpan
import android.text.style.SuperscriptSpan
import android.text.style.TypefaceSpan
import android.text.style.UnderlineSpan

/**
 * Fast, streaming-safe Markdown + LaTeX math to Android Spannable formatter tailored for
 * GoogleTensorTPU app's dark Material 3 palette.
 */
object MarkdownFormatter {

    private const val COLOR_HEADING = 0xFFF8FAFC.toInt()
    private const val COLOR_BOLD = 0xFFF8FAFC.toInt()
    private const val COLOR_INLINE_CODE_BG = 0xFF252A34.toInt()
    private const val COLOR_INLINE_CODE_FG = 0xFFA8C7FA.toInt()
    private const val COLOR_CODE_BLOCK_BG = 0xFF101318.toInt()
    private const val COLOR_CODE_BLOCK_FG = 0xFFD2E3FC.toInt()
    private const val COLOR_CODE_LANG_FG = 0xFF8AB4F8.toInt()
    private const val COLOR_MATH_DISPLAY_FG = 0xFFE8F0FE.toInt()
    private const val COLOR_QUOTE_TEXT = 0xFFBDC1C6.toInt()
    private const val COLOR_LINK = 0xFFA8C7FA.toInt()
    private const val COLOR_MUTED = 0xFF7B828E.toInt()

    private val HEADING_REGEX = Regex("^(#{1,4})\\s+(.*)$")
    private val BULLET_REGEX = Regex("^(\\s*)[*+-]\\s+(.*)$")
    private val NUMBERED_REGEX = Regex("^(\\s*)(\\d+)\\.\\s+(.*)$")
    private val BLOCKQUOTE_REGEX = Regex("^>\\s?(.*)$")
    private val HR_REGEX = Regex("^\\s*([-*_]){3,}\\s*$")
    private val TABLE_SEP_REGEX = Regex("^\\|?[\\s:]*-{2,}[\\s:]*(\\|[\\s:]*-{2,}[\\s:]*)+\\|?\\s*$")

    private val LATEX_COMMANDS: Map<String, String> = mapOf(
        "times" to "×",
        "cdot" to "·",
        "div" to "÷",
        "pm" to "±",
        "mp" to "∓",
        "circ" to "°",
        "degree" to "°",
        "deg" to "°",
        "le" to "≤",
        "leq" to "≤",
        "ge" to "≥",
        "geq" to "≥",
        "ne" to "≠",
        "neq" to "≠",
        "approx" to "≈",
        "equiv" to "≡",
        "sim" to "∼",
        "propto" to "∝",
        "infty" to "∞",
        "to" to "→",
        "rightarrow" to "→",
        "leftarrow" to "←",
        "leftrightarrow" to "↔",
        "Rightarrow" to "⇒",
        "Leftarrow" to "⇐",
        "Leftrightarrow" to "⇔",
        "implies" to "⇒",
        "iff" to "⇔",
        "sum" to "∑",
        "prod" to "∏",
        "int" to "∫",
        "partial" to "∂",
        "nabla" to "∇",
        "in" to "∈",
        "notin" to "∉",
        "subset" to "⊂",
        "subseteq" to "⊆",
        "supset" to "⊃",
        "supseteq" to "⊇",
        "cup" to "∪",
        "cap" to "∩",
        "emptyset" to "∅",
        "forall" to "∀",
        "exists" to "∃",
        "neg" to "¬",
        "land" to "∧",
        "lor" to "∨",
        "angle" to "∠",
        "perp" to "⊥",
        "parallel" to "∥",
        "dots" to "…",
        "ldots" to "…",
        "cdots" to "⋯",
        "quad" to "  ",
        "qquad" to "    ",
        // Greek lowercase
        "alpha" to "α",
        "beta" to "β",
        "gamma" to "γ",
        "delta" to "δ",
        "epsilon" to "ε",
        "varepsilon" to "ε",
        "zeta" to "ζ",
        "eta" to "η",
        "theta" to "θ",
        "vartheta" to "ϑ",
        "iota" to "ι",
        "kappa" to "κ",
        "lambda" to "λ",
        "mu" to "μ",
        "nu" to "ν",
        "xi" to "ξ",
        "pi" to "π",
        "rho" to "ρ",
        "sigma" to "σ",
        "tau" to "τ",
        "upsilon" to "υ",
        "phi" to "φ",
        "varphi" to "φ",
        "chi" to "χ",
        "psi" to "ψ",
        "omega" to "ω",
        // Greek uppercase
        "Gamma" to "Γ",
        "Delta" to "Δ",
        "Theta" to "Θ",
        "Lambda" to "Λ",
        "Xi" to "Ξ",
        "Pi" to "Π",
        "Sigma" to "Σ",
        "Phi" to "Φ",
        "Psi" to "Ψ",
        "Omega" to "Ω",
        // Common math functions rendered upright
        "sin" to "sin",
        "cos" to "cos",
        "tan" to "tan",
        "cot" to "cot",
        "sec" to "sec",
        "csc" to "csc",
        "log" to "log",
        "ln" to "ln",
        "exp" to "exp",
        "lim" to "lim",
        "max" to "max",
        "min" to "min",
        "mod" to "mod"
    )

    fun format(markdown: String): CharSequence {
        if (markdown.isEmpty()) return ""

        val out = SpannableStringBuilder()
        val lines = markdown.replace("\r\n", "\n").split("\n")

        var inCodeBlock = false
        var inDisplayMathBlock = false
        val mathBlockBuffer = StringBuilder()

        var i = 0
        while (i < lines.size) {
            val rawLine = lines[i]
            val trimmed = rawLine.trim()

            // Fenced code blocks (handles unclosed blocks cleanly while streaming)
            if (!inDisplayMathBlock && trimmed.startsWith("```")) {
                if (!inCodeBlock) {
                    inCodeBlock = true
                    val lang = trimmed.removePrefix("```").trim()
                    if (out.isNotEmpty() && !out.endsWith("\n")) out.append("\n")
                    if (lang.isNotEmpty()) {
                        val start = out.length
                        out.append(lang.uppercase())
                        out.setSpan(ForegroundColorSpan(COLOR_CODE_LANG_FG), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.setSpan(RelativeSizeSpan(0.78f), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.setSpan(StyleSpan(Typeface.BOLD), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.append("\n")
                    }
                } else {
                    inCodeBlock = false
                }
                i++
                continue
            }

            if (inCodeBlock) {
                if (out.isNotEmpty() && !out.endsWith("\n")) out.append("\n")
                val lineStart = out.length
                val codeText = if (rawLine.isEmpty()) " " else rawLine
                out.append(codeText)
                out.setSpan(TypefaceSpan("monospace"), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(RelativeSizeSpan(0.88f), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(ForegroundColorSpan(COLOR_CODE_BLOCK_FG), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(BackgroundColorSpan(COLOR_CODE_BLOCK_BG), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(LeadingMarginSpan.Standard(22, 22), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Multi-line display math blocks: $$ ... $$ or \[ ... \]
            if (inDisplayMathBlock) {
                val closeIdx = when {
                    trimmed == "$$" || trimmed == "\\]" -> 0
                    trimmed.endsWith("$$") -> trimmed.length - 2
                    trimmed.endsWith("\\]") -> trimmed.length - 2
                    else -> -1
                }
                if (closeIdx != -1) {
                    if (closeIdx > 0) {
                        if (mathBlockBuffer.isNotEmpty()) mathBlockBuffer.append("\n")
                        mathBlockBuffer.append(trimmed.substring(0, closeIdx).trim())
                    }
                    appendDisplayMathLine(out, mathBlockBuffer.toString())
                    mathBlockBuffer.clear()
                    inDisplayMathBlock = false
                    if (i < lines.lastIndex) out.append("\n")
                } else {
                    if (mathBlockBuffer.isNotEmpty()) mathBlockBuffer.append("\n")
                    mathBlockBuffer.append(trimmed)
                }
                i++
                continue
            }

            // Standalone single-line display math: $$...$$ or \[...\]
            if ((trimmed.startsWith("$$") && trimmed.endsWith("$$") && trimmed.length > 4) ||
                (trimmed.startsWith("\\[") && trimmed.endsWith("\\]") && trimmed.length > 4)
            ) {
                val inner = trimmed.substring(2, trimmed.length - 2).trim()
                appendDisplayMathLine(out, inner)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Opening of multi-line display math block
            if (trimmed == "$$" || trimmed == "\\[" ||
                (trimmed.startsWith("$$") && !trimmed.substring(2).contains("$$")) ||
                (trimmed.startsWith("\\[") && !trimmed.substring(2).contains("\\]"))
            ) {
                inDisplayMathBlock = true
                mathBlockBuffer.clear()
                val rest = trimmed.substring(2).trim()
                if (rest.isNotEmpty()) mathBlockBuffer.append(rest)
                i++
                continue
            }

            // Skip markdown table separator rows like |---|---|
            if (TABLE_SEP_REGEX.matches(trimmed)) {
                i++
                continue
            }

            // Markdown table rows
            if (trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.count { it == '|' } >= 2) {
                if (out.isNotEmpty() && !out.endsWith("\n")) out.append("\n")
                val isHeader = (i + 1 < lines.size) && TABLE_SEP_REGEX.matches(lines[i + 1].trim())
                val cells = trimmed.trim('|').split('|').map { it.trim() }
                val lineStart = out.length
                cells.forEachIndexed { idx, cell ->
                    if (idx > 0) {
                        val sepStart = out.length
                        out.append("  ·  ")
                        out.setSpan(ForegroundColorSpan(COLOR_MUTED), sepStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    }
                    appendInline(out, cell)
                }
                if (isHeader) {
                    out.setSpan(StyleSpan(Typeface.BOLD), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(ForegroundColorSpan(COLOR_HEADING), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                }
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Horizontal rule
            if (HR_REGEX.matches(trimmed)) {
                if (out.isNotEmpty() && !out.endsWith("\n")) out.append("\n")
                val hrStart = out.length
                out.append("────────────")
                out.setSpan(ForegroundColorSpan(COLOR_MUTED), hrStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Headings (# to ####)
            val headingMatch = HEADING_REGEX.matchEntire(trimmed)
            if (headingMatch != null) {
                val level = headingMatch.groupValues[1].length
                val content = headingMatch.groupValues[2]
                if (out.isNotEmpty() && !out.endsWith("\n")) out.append("\n")
                val lineStart = out.length
                appendInline(out, content)
                val scale = when (level) {
                    1 -> 1.24f
                    2 -> 1.15f
                    3 -> 1.07f
                    else -> 1.02f
                }
                out.setSpan(RelativeSizeSpan(scale), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(StyleSpan(Typeface.BOLD), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(ForegroundColorSpan(COLOR_HEADING), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Bullet lists
            val bulletMatch = BULLET_REGEX.matchEntire(rawLine)
            if (bulletMatch != null) {
                val indentLevel = (bulletMatch.groupValues[1].length / 2).coerceIn(0, 3)
                val content = bulletMatch.groupValues[2]
                val bulletChar = if (indentLevel == 0) "• " else "◦ "
                val leadPx = 12 + indentLevel * 28
                val lineStart = out.length
                out.append(bulletChar)
                out.setSpan(ForegroundColorSpan(COLOR_LINK), lineStart, lineStart + bulletChar.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                appendInline(out, content)
                out.setSpan(LeadingMarginSpan.Standard(leadPx, leadPx + 26), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Numbered lists
            val numMatch = NUMBERED_REGEX.matchEntire(rawLine)
            if (numMatch != null) {
                val indentLevel = (numMatch.groupValues[1].length / 2).coerceIn(0, 3)
                val number = numMatch.groupValues[2]
                val content = numMatch.groupValues[3]
                val prefix = "$number. "
                val leadPx = 12 + indentLevel * 28
                val lineStart = out.length
                out.append(prefix)
                out.setSpan(StyleSpan(Typeface.BOLD), lineStart, lineStart + prefix.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(ForegroundColorSpan(COLOR_LINK), lineStart, lineStart + prefix.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                appendInline(out, content)
                out.setSpan(LeadingMarginSpan.Standard(leadPx, leadPx + 34), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Blockquotes
            val quoteMatch = BLOCKQUOTE_REGEX.matchEntire(trimmed)
            if (quoteMatch != null) {
                val content = quoteMatch.groupValues[1]
                val lineStart = out.length
                appendInline(out, content)
                out.setSpan(QuoteSpan(COLOR_LINK), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(ForegroundColorSpan(COLOR_QUOTE_TEXT), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                out.setSpan(StyleSpan(Typeface.ITALIC), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                if (i < lines.lastIndex) out.append("\n")
                i++
                continue
            }

            // Normal text line
            appendInline(out, rawLine)
            if (i < lines.lastIndex) out.append("\n")
            i++
        }

        // Flush unclosed multi-line math block cleanly during streaming
        if (inDisplayMathBlock && mathBlockBuffer.isNotEmpty()) {
            appendDisplayMathLine(out, mathBlockBuffer.toString())
        }

        // Trim trailing extra newline if present
        while (out.isNotEmpty() && out.endsWith("\n")) {
            out.delete(out.length - 1, out.length)
        }
        return out
    }

    private fun appendDisplayMathLine(out: SpannableStringBuilder, latex: String) {
        val lineStart = out.length
        appendLatexMath(out, latex)
        out.setSpan(ForegroundColorSpan(COLOR_MATH_DISPLAY_FG), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        out.setSpan(RelativeSizeSpan(1.05f), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        out.setSpan(LeadingMarginSpan.Standard(24, 24), lineStart, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
    }

    private fun appendInline(out: SpannableStringBuilder, text: String) {
        var idx = 0
        val len = text.length
        while (idx < len) {
            // 1. Inline code: `code`
            if (text[idx] == '`') {
                val end = text.indexOf('`', idx + 1)
                if (end != -1) {
                    val content = text.substring(idx + 1, end)
                    val s = out.length
                    out.append(" $content ")
                    out.setSpan(TypefaceSpan("monospace"), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(RelativeSizeSpan(0.9f), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(BackgroundColorSpan(COLOR_INLINE_CODE_BG), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(ForegroundColorSpan(COLOR_INLINE_CODE_FG), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = end + 1
                    continue
                }
            }

            // 1.5 Escaped dollar sign in prose: \$ -> $
            if (idx + 1 < len && text[idx] == '\\' && text[idx + 1] == '$') {
                out.append('$')
                idx += 2
                continue
            }

            // 2. Display math inline: $$...$$
            if (idx + 1 < len && text[idx] == '$' && text[idx + 1] == '$') {
                val end = text.indexOf("$$", idx + 2)
                if (end != -1) {
                    val s = out.length
                    appendLatexMath(out, text.substring(idx + 2, end).trim())
                    out.setSpan(ForegroundColorSpan(COLOR_MATH_DISPLAY_FG), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = end + 2
                    continue
                }
            }

            // 3. Inline LaTeX math: \(...\) or \[...\]
            if (idx + 1 < len && text[idx] == '\\' && (text[idx + 1] == '(' || text[idx + 1] == '[')) {
                val closeDelim = if (text[idx + 1] == '(') "\\)" else "\\]"
                val end = text.indexOf(closeDelim, idx + 2)
                if (end != -1) {
                    appendLatexMath(out, text.substring(idx + 2, end).trim())
                    idx = end + 2
                    continue
                }
            }

            // 4. Inline LaTeX math: $...$ (guards against currency like "$50 and $100")
            if (text[idx] == '$' && (idx == 0 || text[idx - 1] != '\\') && idx + 1 < len && !text[idx + 1].isWhitespace()) {
                val end = findClosingInlineDollar(text, idx + 1)
                if (end != -1) {
                    val inner = text.substring(idx + 1, end)
                    appendLatexMath(out, inner)
                    idx = end + 1
                    continue
                }
            }

            // 5. Links: [label](url)
            if (text[idx] == '[') {
                val closeBracket = text.indexOf(']', idx + 1)
                if (closeBracket != -1 && closeBracket + 1 < len && text[closeBracket + 1] == '(') {
                    val closeParen = text.indexOf(')', closeBracket + 2)
                    if (closeParen != -1) {
                        val label = text.substring(idx + 1, closeBracket)
                        val s = out.length
                        out.append(label)
                        out.setSpan(ForegroundColorSpan(COLOR_LINK), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.setSpan(UnderlineSpan(), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        idx = closeParen + 1
                        continue
                    }
                }
            }

            // 6. Bold + Italic: ***text***
            if (idx + 2 < len && text[idx] == '*' && text[idx + 1] == '*' && text[idx + 2] == '*') {
                val end = text.indexOf("***", idx + 3)
                if (end != -1) {
                    val s = out.length
                    appendInline(out, text.substring(idx + 3, end))
                    out.setSpan(StyleSpan(Typeface.BOLD_ITALIC), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(ForegroundColorSpan(COLOR_BOLD), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = end + 3
                    continue
                }
            }

            // 7. Bold: **text** or __text__
            if (idx + 1 < len && ((text[idx] == '*' && text[idx + 1] == '*') || (text[idx] == '_' && text[idx + 1] == '_'))) {
                val delim = text.substring(idx, idx + 2)
                val end = text.indexOf(delim, idx + 2)
                if (end != -1) {
                    val s = out.length
                    appendInline(out, text.substring(idx + 2, end))
                    out.setSpan(StyleSpan(Typeface.BOLD), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(ForegroundColorSpan(COLOR_BOLD), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = end + 2
                    continue
                }
            }

            // 8. Strikethrough: ~~text~~
            if (idx + 1 < len && text[idx] == '~' && text[idx + 1] == '~') {
                val end = text.indexOf("~~", idx + 2)
                if (end != -1) {
                    val s = out.length
                    appendInline(out, text.substring(idx + 2, end))
                    out.setSpan(StrikethroughSpan(), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = end + 2
                    continue
                }
            }

            // 9. Italic: *text* (only when not surrounded by whitespace like 2 * 3)
            if (text[idx] == '*' && idx + 1 < len && !text[idx + 1].isWhitespace()) {
                val end = text.indexOf('*', idx + 1)
                if (end != -1 && end > idx + 1 && !text[end - 1].isWhitespace()) {
                    val s = out.length
                    appendInline(out, text.substring(idx + 1, end))
                    out.setSpan(StyleSpan(Typeface.ITALIC), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = end + 1
                    continue
                }
            }

            out.append(text[idx])
            idx++
        }
    }

    private fun findClosingInlineDollar(text: String, startFrom: Int): Int {
        var i = startFrom
        while (i < text.length) {
            if (text[i] == '$' && text[i - 1] != '\\') {
                // Reject "$50 and $100" where there is whitespace right before the second '$'
                if (i > startFrom && !text[i - 1].isWhitespace()) {
                    // Reject if followed immediately by a digit (currency like "$50 and $100")
                    if (i + 1 < text.length && text[i + 1].isDigit()) {
                        return -1
                    }
                    return i
                }
                return -1
            }
            i++
        }
        return -1
    }

    /**
     * Converts a LaTeX math expression (without outer $ / $$) into crisp Unicode + Android
     * SuperscriptSpan / SubscriptSpan text.
     */
    private fun appendLatexMath(out: SpannableStringBuilder, latex: String) {
        var idx = 0
        val len = latex.length

        while (idx < len) {
            val ch = latex[idx]

            // Backslash commands
            if (ch == '\\') {
                idx++
                if (idx >= len) break
                val next = latex[idx]
                // Single-char escaped symbols: \, \; \: \! \% \{ \} \$ \\ \_
                if (!next.isLetter()) {
                    when (next) {
                        ',', ';', ':', ' ' -> out.append(' ')
                        '!' -> Unit
                        '\\' -> out.append('\n')
                        else -> out.append(next)
                    }
                    idx++
                    continue
                }

                val cmdStart = idx
                while (idx < len && latex[idx].isLetter()) idx++
                val cmd = latex.substring(cmdStart, idx)

                when (cmd) {
                    "left", "right", "big", "Big", "bigg", "Bigg" -> {
                        // Sizing prefixes: skip, keep the delimiter that follows
                        if (idx < len && latex[idx] == '.') idx++
                    }
                    "text", "textrm", "mathrm", "operatorname", "mbox", "mathsf", "mathtt", "mathcal", "ce" -> {
                        val (arg, nextIdx) = readBracedGroup(latex, idx)
                        if (arg != null) {
                            if (cmd == "ce" || cmd == "mathrm") {
                                appendLatexMath(out, arg)
                            } else {
                                out.append(arg)
                            }
                            idx = nextIdx
                        }
                    }
                    "mathbb" -> {
                        val (arg, nextIdx) = readBracedGroup(latex, idx)
                        if (arg != null) {
                            val mapped = when (arg.trim()) {
                                "R" -> "ℝ"
                                "Z" -> "ℤ"
                                "N" -> "ℕ"
                                "Q" -> "ℚ"
                                "C" -> "ℂ"
                                else -> arg
                            }
                            out.append(mapped)
                            idx = nextIdx
                        }
                    }
                    "boxed" -> {
                        val (arg, nextIdx) = readBracedGroup(latex, idx)
                        if (arg != null) {
                            val s = out.length
                            appendLatexMath(out, arg)
                            out.setSpan(StyleSpan(Typeface.BOLD), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                            out.setSpan(ForegroundColorSpan(COLOR_BOLD), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                            idx = nextIdx
                        }
                    }
                    "mathbf", "textbf", "boldsymbol", "bm" -> {
                        val (arg, nextIdx) = readBracedGroup(latex, idx)
                        if (arg != null) {
                            val s = out.length
                            appendLatexMath(out, arg)
                            out.setSpan(StyleSpan(Typeface.BOLD), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                            idx = nextIdx
                        }
                    }
                    "mathit", "textit" -> {
                        val (arg, nextIdx) = readBracedGroup(latex, idx)
                        if (arg != null) {
                            val s = out.length
                            appendLatexMath(out, arg)
                            out.setSpan(StyleSpan(Typeface.ITALIC), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                            idx = nextIdx
                        }
                    }
                    "frac", "dfrac", "tfrac" -> {
                        val (num, afterNum) = readMathArg(latex, idx)
                        val (den, afterDen) = readMathArg(latex, afterNum)
                        if (num != null && den != null) {
                            val needsNumParens = num.contains('+') || num.contains('-') || num.trim().contains(' ')
                            val needsDenParens = den.contains('+') || den.contains('-') || den.trim().contains(' ')
                            if (needsNumParens) out.append('(')
                            appendLatexMath(out, num.trim())
                            if (needsNumParens) out.append(')')
                            out.append('/')
                            if (needsDenParens) out.append('(')
                            appendLatexMath(out, den.trim())
                            if (needsDenParens) out.append(')')
                            idx = afterDen
                        }
                    }
                    "sqrt" -> {
                        // Optional root index e.g. \sqrt[3]{8}
                        if (idx < len && latex[idx] == '[') {
                            val closeBracket = latex.indexOf(']', idx + 1)
                            if (closeBracket != -1) {
                                val root = latex.substring(idx + 1, closeBracket).trim()
                                val s = out.length
                                appendLatexMath(out, root)
                                out.setSpan(SuperscriptSpan(), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                                out.setSpan(RelativeSizeSpan(0.7f), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                                idx = closeBracket + 1
                            }
                        }
                        val (arg, afterArg) = readMathArg(latex, idx)
                        out.append("√")
                        if (arg != null) {
                            val trimmedArg = arg.trim()
                            val singleToken = trimmedArg.length <= 2 && !trimmedArg.contains(' ')
                            if (!singleToken) out.append('(')
                            appendLatexMath(out, trimmedArg)
                            if (!singleToken) out.append(')')
                            idx = afterArg
                        }
                    }
                    else -> {
                        val mapped = LATEX_COMMANDS[cmd]
                        if (mapped != null) {
                            out.append(mapped)
                        } else {
                            out.append(cmd)
                        }
                    }
                }
                continue
            }

            // Superscript: ^... (special-case ^\circ -> ° directly without shrinking!)
            if (ch == '^') {
                val (arg, nextIdx) = readMathArg(latex, idx + 1)
                if (arg != null) {
                    val trimmedArg = arg.trim()
                    if (trimmedArg == "\\circ" || trimmedArg == "\\degree" || trimmedArg == "°") {
                        out.append("°")
                    } else {
                        val s = out.length
                        appendLatexMath(out, trimmedArg)
                        out.setSpan(SuperscriptSpan(), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.setSpan(RelativeSizeSpan(0.75f), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    }
                    idx = nextIdx
                    continue
                }
            }

            // Subscript: _...
            if (ch == '_') {
                val (arg, nextIdx) = readMathArg(latex, idx + 1)
                if (arg != null) {
                    val s = out.length
                    appendLatexMath(out, arg.trim())
                    out.setSpan(SubscriptSpan(), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    out.setSpan(RelativeSizeSpan(0.75f), s, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    idx = nextIdx
                    continue
                }
            }

            // Grouping braces { ... } inside math
            if (ch == '{') {
                val (arg, nextIdx) = readBracedGroup(latex, idx)
                if (arg != null) {
                    appendLatexMath(out, arg)
                    idx = nextIdx
                    continue
                }
            }

            if (ch == '}') {
                idx++
                continue
            }

            out.append(ch)
            idx++
        }
    }

    private fun readBracedGroup(text: String, start: Int): Pair<String?, Int> {
        var i = start
        while (i < text.length && text[i].isWhitespace()) i++
        if (i >= text.length || text[i] != '{') return null to start
        var depth = 0
        val contentStart = i + 1
        while (i < text.length) {
            if (text[i] == '\\' && i + 1 < text.length) {
                i += 2
                continue
            }
            if (text[i] == '{') depth++
            else if (text[i] == '}') {
                depth--
                if (depth == 0) {
                    return text.substring(contentStart, i) to (i + 1)
                }
            }
            i++
        }
        // Unclosed brace (mid-stream): return what we have so far
        return text.substring(contentStart) to text.length
    }

    private fun readMathArg(text: String, start: Int): Pair<String?, Int> {
        var i = start
        while (i < text.length && text[i].isWhitespace()) i++
        if (i >= text.length) return null to start
        if (text[i] == '{') return readBracedGroup(text, i)
        if (text[i] == '\\') {
            var j = i + 1
            if (j < text.length && text[j].isLetter()) {
                while (j < text.length && text[j].isLetter()) j++
            } else if (j < text.length) {
                j++
            }
            return text.substring(i, j) to j
        }
        return text[i].toString() to (i + 1)
    }
}
