package io.github.novoodi.llamaclassify

import org.junit.Assert.assertEquals
import org.junit.Test

class ControlTokenSanitizerTest {
    @Test
    fun rewritesControlLikeTokens() {
        val raw = "hello <|fim_suffix|> world <|box_start|> end <|open"
        assertEquals("hello <¦fim_suffix¦> world <¦box_start¦> end <|open", ControlTokenSanitizer.sanitize(raw))
    }
}
