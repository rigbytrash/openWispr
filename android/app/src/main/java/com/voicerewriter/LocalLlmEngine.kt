package com.voicerewriter

import android.content.Context
import android.util.Log
import com.voicerewriter.textproc.AppContext
import com.arm.aichat.AiChat
import com.arm.aichat.InferenceEngine
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emitAll
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.transform
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

/**
 * On-device LLM rewrite via llama.cpp (vendored `:llm` / ARM aichat). Same role as the cloud
 * path in [RewriteEngine] — picked by the LLM provider.
 *
 * Every rewrite must be independent of the previous ones, and the native engine accumulates
 * chat history. That used to be handled by unloading and reloading the whole model on every
 * call (~400MB of weights) and re-decoding the system prompt. Now the model stays loaded and
 * [InferenceEngine.resetConversation] rewinds the context to just after the system prompt,
 * which is the same state a fresh load produces. A different model file still reloads, and a
 * different system prompt (another app category) is decoded in place. A mutex serializes it.
 */
object LocalLlmEngine {

    private val mutex = Mutex()

    /** Model file currently loaded into the engine, so a model switch still reloads. */
    private var loadedPath: String? = null

    /** Cap output to roughly the input size so a looping model can't ramble. */
    private fun predictLengthFor(text: String): Int {
        val words = text.trim().split(Regex("\\s+")).count { it.isNotEmpty() }
        return (words * 2 + 48).coerceIn(48, 512)
    }

    /** Stream the rewrite for [prompt] applied to [text]. Mirrors RewriteEngine.streamWithPrompt. */
    fun streamWithPrompt(context: Context, settings: Settings, prompt: String, text: String): Flow<String> = flow {
        val file = LlmModelManager.modelFile(context, settings.model)
        if (!file.exists()) {
            throw IllegalStateException("On-device model not downloaded. Open Settings → On-device LLM → Download.")
        }
        val isFinetune = settings.model == LlmModelManager.FINETUNE_MODEL_ID
        val system: String
        val user: String
        if (isFinetune) {
            // The fine-tune was trained on its own SYSTEM (with /no_think) + per-app tone,
            // and a bare transcript as the user turn. Feed exactly that — anything else
            // (the lean prompt, a DICTATION_PROMPT prefix) is off-distribution.
            val category = AppContext.categoryFor(OpenWisprAccessibilityService.lastHostPackage, text).key
            system = RewriteEngine.buildFinetuneSystemPrompt(category)
            user = text
        } else {
            // Lean prompt + marker-free user turn: tiny models loop on the full guardrails.
            system = RewriteEngine.buildLocalSystemPrompt(settings)
            // Qwen3 has a reasoning mode on by default; "/no_think" disables it so we get
            // the answer directly instead of (capped) chain-of-thought.
            user = RewriteEngine.buildLocalUserContent(prompt, text) +
                if (settings.model.startsWith("qwen")) " /no_think" else ""
        }
        val engine = AiChat.getInferenceEngine(context.applicationContext)

        mutex.withLock {
            awaitReady(engine)
            val path = file.absolutePath
            val t0 = System.nanoTime()
            // Reuse the loaded model when we can; any failure there falls back to the old path.
            val reused = engine.state.value is InferenceEngine.State.ModelReady && loadedPath == path &&
                runCatching { engine.resetConversation(system) }
                    .onFailure { Log.w("LocalLlmEngine", "rewind failed, reloading", it) }
                    .isSuccess
            if (!reused) {
                loadedPath = null
                val st = engine.state.value
                if (st is InferenceEngine.State.ModelReady || st is InferenceEngine.State.Error) {
                    engine.cleanUp() // unloads, or clears a failed rewind's error state
                    awaitInitialized(engine)
                }
                engine.loadModel(path)
                engine.setSystemPrompt(system) // must be right after load
                loadedPath = path
            }
            Log.i("LocalLlmEngine", "prepare=${(System.nanoTime() - t0) / 1_000_000}ms reused=$reused")
        }

        Log.i("LocalLlmEngine", "model=${settings.model} userLen=${user.length} userTail='${user.takeLast(160)}'")
        // Suppress emission once the model starts repeating, but DON'T cancel the
        // upstream — cancelling surfaces as a CancellationException and the caller
        // would never see normal completion. Let generation finish (it's capped).
        val acc = StringBuilder()
        var stopped = false
        emitAll(
            engine.sendUserPrompt(user, predictLength = predictLengthFor(text))
                .transform { token ->
                    if (stopped) return@transform
                    acc.append(token)
                    if (acc.contains("<<<") || acc.contains("TEXT>>>") || RewriteEngine.looksRepeating(acc)) {
                        stopped = true
                    } else {
                        emit(token)
                    }
                }
        )
        Log.i("LocalLlmEngine", "raw='${acc.toString().take(240)}'")
    }

    /** Wait until the engine is idle (initialized or a model is ready). */
    private suspend fun awaitReady(engine: InferenceEngine) {
        val s = engine.state.first {
            it is InferenceEngine.State.Initialized ||
                it is InferenceEngine.State.ModelReady ||
                it is InferenceEngine.State.Error
        }
        if (s is InferenceEngine.State.Error) throw s.exception
    }

    private suspend fun awaitInitialized(engine: InferenceEngine) {
        val s = engine.state.first {
            it is InferenceEngine.State.Initialized || it is InferenceEngine.State.Error
        }
        if (s is InferenceEngine.State.Error) throw s.exception
    }
}
