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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class MarkdownFormatterTest {

    @Test
    fun temperatureConversionFromScreenshot_rendersCleanlyWithoutRawLatex() {
        val input = """
            To convert a temperature from **Celsius (${'$'}\text{C}${'$'})** to **Fahrenheit (${'$'}\text{F}${'$'})**, you use the standard conversion formula:

            ${'$'}${'$'}\text{F} = (\text{C} \times 9/5) + 32${'$'}${'$'}

            **Calculation for ${'$'}50^\circ\text{C}${'$'}**

            Let ${'$'}C = 50${'$'}.

            1. **Multiply by ${'$'}\frac{9}{5}${'$'} (or 1.8):**
               ${'$'}${'$'}50 \times \frac{9}{5} = \frac{450}{5} = 90${'$'}${'$'}

            2. **Add 32:**
               ${'$'}${'$'}90 + 32 = 122${'$'}${'$'}

            **Answer**

            **${'$'}50^\circ\text{C}${'$'} is equal to ${'$'}122^\circ\text{F}${'$'}.**
        """.trimIndent()

        val rendered = MarkdownFormatter.format(input).toString()

        assertTrue("Expected Celsius (C), got:\n$rendered", rendered.contains("Celsius (C)"))
        assertTrue("Expected Fahrenheit (F), got:\n$rendered", rendered.contains("Fahrenheit (F)"))
        assertTrue("Expected F = (C × 9/5) + 32, got:\n$rendered", rendered.contains("F = (C × 9/5) + 32"))
        assertTrue("Expected Calculation for 50°C, got:\n$rendered", rendered.contains("Calculation for 50°C"))
        assertTrue("Expected Multiply by 9/5, got:\n$rendered", rendered.contains("Multiply by 9/5 (or 1.8):"))
        assertTrue("Expected 50 × 9/5 = 450/5 = 90, got:\n$rendered", rendered.contains("50 × 9/5 = 450/5 = 90"))
        assertTrue("Expected 50°C is equal to 122°F., got:\n$rendered", rendered.contains("50°C is equal to 122°F."))
        assertFalse("Should not contain raw dollar signs:\n$rendered", rendered.contains("$"))
        assertFalse("Should not contain raw backslashes:\n$rendered", rendered.contains("\\"))
    }

    @Test
    fun quadraticFormulaGreekAndBoxed_renderCleanly() {
        val input = """
            ${'$'}${'$'}x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}${'$'}${'$'}
            Area: \(A = \pi r^2\) and \(\sqrt[3]{8} = 2\), \(x \in \mathbb{R}\), \(\mathcal{O}(n \log n)\)
            Final: ${'$'}${'$'}\boxed{122^{\circ}\text{F}}${'$'}${'$'}
        """.trimIndent()

        val rendered = MarkdownFormatter.format(input).toString()

        assertTrue("Expected quadratic formula, got:\n$rendered", rendered.contains("x = (-b ± √(b2 - 4ac))/2a"))
        assertTrue("Expected circle area with π, got:\n$rendered", rendered.contains("A = π r2"))
        assertTrue("Expected cube root, got:\n$rendered", rendered.contains("3√8 = 2"))
        assertTrue("Expected ℝ, got:\n$rendered", rendered.contains("x ∈ ℝ"))
        assertTrue("Expected O(n log n), got:\n$rendered", rendered.contains("O(n log n)"))
        assertTrue("Expected boxed 122°F, got:\n$rendered", rendered.contains("122°F"))
        assertFalse("Should not leak boxed command:\n$rendered", rendered.contains("boxed"))
    }

    @Test
    fun currencyAmounts_arePreservedLiterally() {
        val input = "This book costs ${'$'}50 or ${'$'}100, range (${'$'}50-${'$'}100), or escaped \\${'$'}25."
        val rendered = MarkdownFormatter.format(input).toString()

        assertEquals("This book costs $50 or $100, range ($50-$100), or escaped $25.", rendered)
    }

    @Test
    fun codeBlocks_preserveRawLatexWithoutFormatting() {
        val input = """
            ```latex
            \frac{9}{5} + 32 = ${'$'}x${'$'}
            ```
        """.trimIndent()

        val rendered = MarkdownFormatter.format(input).toString()
        assertTrue("Expected raw latex inside code fence, got:\n$rendered", rendered.contains("\\frac{9}{5} + 32 = \$x\$"))
    }

    @Test
    fun unclosedStreamingBlocks_doNotCrash() {
        val partialMath = "Formula: ${'$'}${'$'}\n\\frac{a+b}{c"
        val partialCode = "```c\nint main() {"
        assertTrue(MarkdownFormatter.format(partialMath).isNotEmpty())
        assertTrue(MarkdownFormatter.format(partialCode).isNotEmpty())
    }
}
