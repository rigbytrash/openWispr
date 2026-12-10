package com.voicerewriter

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.util.Log
import android.widget.Toast
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking

/**
 * A bubble dictation that runs inside [BubbleService] itself, with no Activity.
 *
 * The old path launches RewriteActivity because the mic needs a visible app. That activity
 * takes window focus, so the host field loses focus and its keyboard closes. But a visible
 * overlay window already counts the app as visible for while-in-use permissions, so the
 * bubble's foreground service can add the `microphone` type at tap time and record here,
 * leaving the host app's focus, field and keyboard untouched.
 *
 * Drives [DictationController] for the pipeline and delivers the take the same way the
 * no-sheet activity path does: accessibility insert, clipboard as the fallback.
 */
class BubbleDictation(private val service: BubbleService) {

    private companion object { const val TAG = "BubbleDictation" }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val repo = SettingsRepository(service.applicationContext)
    private val controller = DictationController(service, scope)
    private var settings: Settings? = null
    private var loudest = 0

    init {
        controller.feedback = object : DictationController.Feedback {
            override fun onRecordingStarted() = service.showRecording()
            override fun onAmplitude(raw: Int) {
                if (raw > loudest) loudest = raw
                service.showAmplitude(raw)
            }
            override fun onRecordingStopped() {}
        }
        controller.onTake = ::deliver
        scope.launch {
            controller.stage.collect { stage ->
                when (stage) {
                    DictationController.Stage.TRANSCRIBING -> {
                        // All-zero audio is what a silenced mic looks like. Should a device ever
                        // record that way, this makes it findable in a bug report.
                        if (loudest == 0) Log.w(TAG, "take was silent: the mic may have been silenced")
                        service.showWorking()
                    }
                    DictationController.Stage.CORRECTING -> service.showWorking()
                    DictationController.Stage.ERROR -> {
                        toast(controller.error.value ?: "Dictation failed.")
                        controller.cancel() // keeps the audio: retryable from Home
                        finish()
                    }
                    else -> {}
                }
            }
        }
    }

    /**
     * Start a take here, if this device allows it. False means nothing started and the caller
     * should fall back to RewriteActivity: Review-before-insert is on (that needs the sheet),
     * or Android refused the microphone service type.
     */
    fun start(pushToTalk: Boolean): Boolean {
        val s = runCatching { runBlocking { repo.get() } }.getOrNull() ?: return false
        if (s.reviewBeforeInsert) return false
        if (!service.addMicType()) {
            Log.i(TAG, "microphone service type refused; using RewriteActivity")
            return false
        }
        settings = s
        loudest = 0
        // Set before start so the second tap (or the finger lifting) reaches us. It stays set
        // until the take is delivered, so a tap while transcribing is a no-op, not a new take.
        BubbleService.recordingStopper = { settings?.let { controller.stop(it) } }
        // Snapshot the host now; see DictationController.start.
        controller.start(s, OpenWisprAccessibilityService.lastHostPackage, holdToTalk = pushToTalk)
        // The finger may already be up: a quick press-and-release.
        if (pushToTalk && !BubbleService.holdingToTalk) controller.stop(s)
        return true
    }

    private fun deliver(take: DictationController.Take) {
        val text = take.text
        if (!OpenWisprAccessibilityService.enqueueInsert(text)) setClipboard(text)
        LastDictation.set(service, text)
        controller.record(take, text, edited = false)
        controller.settle(take, text)
        finish()
    }

    private fun finish() {
        BubbleService.recordingStopper = null
        service.showIdle()
        service.dropMicType()
    }

    fun release() {
        controller.cancel()
        BubbleService.recordingStopper = null
        scope.cancel()
    }

    private fun setClipboard(text: String) {
        val cm = service.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("OpenWispr", text))
    }

    private fun toast(msg: String) = Toast.makeText(service, msg, Toast.LENGTH_LONG).show()
}
