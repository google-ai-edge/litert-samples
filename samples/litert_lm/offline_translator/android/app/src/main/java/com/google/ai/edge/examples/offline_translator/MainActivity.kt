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

package com.google.ai.edge.examples.offline_translator

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.util.Log
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : Activity() {
  private enum class Operation { CHECKING, LOADING, DOWNLOADING, TRANSLATING, TESTING }

  private val main = Handler(Looper.getMainLooper())
  private val pauseDownload = AtomicBoolean()
  private lateinit var translationEngine: TranslationEngine
  private var modelStore: ModelStore? = null
  private var verifiedModel: File? = null
  private var engineReady = false
  private var operation: Operation? = null
  private var pendingSelfTest = false

  private val settings by lazy { getSharedPreferences("settings", MODE_PRIVATE) }
  private var source = Language.ENGLISH
  private var target = Language.CHINESE
  private var useGpu = true
  private var inputRevision = 0
  private var outputReady = false

  private lateinit var networkLabel: TextView
  private lateinit var status: TextView
  private lateinit var modelSize: TextView
  private lateinit var input: EditText
  private lateinit var output: TextView
  private lateinit var fromPicker: Spinner
  private lateinit var toPicker: Spinner
  private lateinit var swap: Button
  private lateinit var translate: Button
  private lateinit var download: Button
  private lateinit var importLocal: Button
  private lateinit var copy: Button
  private lateinit var share: Button
  private lateinit var settingsButton: Button

  private val connectivity by lazy { getSystemService(ConnectivityManager::class.java) }
  private val connectionStatus = ConnectionStatus()
  private val networkCallback = object : ConnectivityManager.NetworkCallback() {
    override fun onAvailable(network: Network) = connectionStatus.onAvailable()
    override fun onLost(network: Network) {
      connectionStatus.onLost()
      networkLabel.text = connectionStatus.label
    }
    override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) =
      showConnection(capabilities)
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    source = savedLanguage("source", Language.ENGLISH)
    val targets = TranslationPrompt.targetsFor(source)
    target = savedLanguage("target", Language.CHINESE).takeIf { it in targets } ?: targets.first()
    useGpu = settings.getBoolean("gpu", true)
    translationEngine = TranslationEngine(cacheDir)
    modelStore = getExternalFilesDir(null)?.let { ModelStore(File(it, "models")) }
    buildScreen()
    if (savedInstanceState == null) acceptIntent(intent)
    checkLocalModel()
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    acceptIntent(intent)
    if (pendingSelfTest && operation == null && !engineReady) checkLocalModel()
    runSelfTestIfReady()
  }

  override fun onStart() {
    super.onStart()
    connectivity.registerDefaultNetworkCallback(networkCallback, main)
    showConnection(connectivity.getNetworkCapabilities(connectivity.activeNetwork))
  }

  override fun onStop() {
    connectivity.unregisterNetworkCallback(networkCallback)
    super.onStop()
  }

  override fun onDestroy() {
    pauseDownload.set(true)
    WORKER.execute { translationEngine.close() }
    super.onDestroy()
  }

  private fun acceptIntent(intent: Intent) {
    if (intent.action == Intent.ACTION_SEND && Intent.normalizeMimeType(intent.type) == "text/plain") {
      intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.let {
        fillInput(SharedText.withoutTrailingLink(it.toString()))
      }
    } else if (BuildConfig.DEBUG && intent.getBooleanExtra(AutoRun.EXTRA, false)) {
      pendingSelfTest = true
    }
  }

  private fun showConnection(capabilities: NetworkCapabilities?) {
    connectionStatus.onCapabilitiesChanged(
      capabilities?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) == true
    )
    networkLabel.text = connectionStatus.label
  }

  private fun checkLocalModel() {
    val store = modelStore ?: run {
      status.text = "App storage is unavailable."
      refreshActions()
      return
    }
    start(Operation.CHECKING, "Checking local model…")
    WORKER.execute {
      val result = runCatching { store.openLocal() }
      onScreen {
        operation = null
        result.fold(
          onSuccess = { model ->
            verifiedModel = model
            if (model != null) loadEngine(model)
            else status.text = "Download the model once to translate offline."
          },
          onFailure = {
            status.text = modelVerificationMessage(debug = BuildConfig.DEBUG)
          },
        )
        refreshActions()
      }
    }
  }

  private fun downloadModel() {
    val store = modelStore ?: return
    pauseDownload.set(false)
    start(Operation.DOWNLOADING, "Connecting to download the model…")
    WORKER.execute {
      val result = runCatching {
        store.download(pauseDownload::get) { phase, received ->
          onScreen {
            if (!pauseDownload.get()) {
              status.text = when (phase) {
                ModelStore.Phase.DOWNLOADING ->
                  "Downloaded %,d of %,d bytes".format(Locale.US, received, ModelStore.MODEL.bytes)
                ModelStore.Phase.VERIFYING -> "Verifying the download…"
              }
            }
          }
        }
      }
      onScreen {
        operation = null
        result.fold(
          onSuccess = { model ->
            verifiedModel = model
            loadEngine(model)
          },
          onFailure = { error ->
            status.text = when {
              pauseDownload.get() -> "Download paused. Tap Download model to resume."
              error is IllegalStateException -> error.message ?: "Could not verify the model."
              else -> "Download interrupted. Tap Download model to retry."
            }
          },
        )
        refreshActions()
      }
    }
  }

  private fun loadEngine(model: File) {
    engineReady = false
    start(Operation.LOADING, "Preparing translation…")
    val gpu = useGpu
    WORKER.execute {
      val result = runCatching { translationEngine.open(model, gpu) }
      onScreen {
        operation = null
        engineReady = result.isSuccess
        status.text = when {
          engineReady -> ""
          gpu -> "The GPU could not start. Choose CPU in Settings and try again."
          else -> "Translation could not start. Try another device."
        }
        result.exceptionOrNull()?.let { Log.e(TranslationEngine.TAG, "Engine startup failed", it) }
        refreshActions()
        runSelfTestIfReady()
      }
    }
  }

  private fun translateInput() {
    if (!engineReady || operation != null || input.text.isBlank()) return
    val text = input.text.toString()
    val from = source
    val to = target
    val revision = inputRevision
    getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(input.windowToken, 0)
    outputReady = false
    output.text = ""
    start(Operation.TRANSLATING, "Translating…")
    WORKER.execute {
      val result = runCatching {
        translationEngine.translate(text, from, to) { streamed ->
          onScreen {
            if (revision == inputRevision) output.text = streamed
          }
        }
      }
      onScreen {
        operation = null
        status.text = ""
        if (revision == inputRevision) {
          result.fold(
            onSuccess = {
              output.text = it.text
              outputReady = it.text.isNotBlank()
              if (!outputReady) status.text = "No translation was produced. Try a shorter passage."
            },
            onFailure = { error ->
              output.text = ""
              status.text = if (error is TranslationEngine.TextTooLong) {
                "This text is too long. Select a shorter passage."
              } else {
                Log.w(TranslationEngine.TAG, "Translation failed (${error.javaClass.simpleName})")
                "Translation could not finish. Try again."
              }
            },
          )
        }
        refreshActions()
        runSelfTestIfReady()
      }
    }
  }

  private fun runSelfTestIfReady() {
    if (!pendingSelfTest || !engineReady || operation != null) return
    pendingSelfTest = false
    start(Operation.TESTING, "Running the developer self-test…")
    val gpu = useGpu
    WORKER.execute {
      val result = runCatching { AutoRun.run(translationEngine, gpu, filesDir) }
      result.exceptionOrNull()?.let { Log.e(TranslationEngine.TAG, "SELF_TEST_FAILED", it) }
      onScreen {
        operation = null
        status.text = if (result.getOrDefault(false)) "Self-test passed." else "Self-test failed."
        refreshActions()
      }
    }
  }

  private fun start(next: Operation, message: String) {
    operation = next
    status.text = message
    refreshActions()
  }

  private fun onScreen(action: () -> Unit) {
    main.post { if (!isDestroyed) action() }
  }

  private fun fillInput(text: CharSequence) {
    input.setText(text.toString())
    input.setSelection(input.length())
  }

  private fun onInputChanged() {
    inputRevision++
    outputReady = false
    output.text = ""
    if (engineReady && operation == null) status.text = ""
    refreshActions()
  }

  private fun savedLanguage(key: String, fallback: Language): Language =
    Language.entries.find { it.name == settings.getString(key, null) } ?: fallback

  private fun setLanguages(from: Language, to: Language) {
    if (from == source && to == target) return
    val sourceChanged = from != source
    source = from
    target = to
    settings.edit().putString("source", source.name).putString("target", target.name).apply()
    fromPicker.setSelection(Language.entries.indexOf(source))
    val targets = TranslationPrompt.targetsFor(source)
    if (sourceChanged) toPicker.adapter = languageAdapter(targets)
    toPicker.setSelection(targets.indexOf(target))
    onInputChanged()
  }

  private fun refreshActions() {
    val modelSetup = modelSetupVisibility(
      needsModel = verifiedModel == null && modelStore != null,
      checking = operation == Operation.CHECKING,
      debug = BuildConfig.DEBUG,
    )
    modelSize.visibility = if (modelSetup.downloadAndSize) View.VISIBLE else View.GONE
    download.visibility = if (modelSetup.downloadAndSize) View.VISIBLE else View.GONE
    download.text = if (operation == Operation.DOWNLOADING) "Pause download" else "Download model"
    download.isEnabled =
      operation == null || (operation == Operation.DOWNLOADING && !pauseDownload.get())
    importLocal.visibility = if (modelSetup.importLocal) View.VISIBLE else View.GONE
    importLocal.isEnabled = operation == null
    translate.isEnabled = engineReady && operation == null && input.text.isNotBlank()
    translate.text = if (operation == Operation.TRANSLATING) "Translating…" else "Translate"
    status.visibility = if (status.text.isBlank()) View.GONE else View.VISIBLE
    settingsButton.isEnabled = operation == null
    copy.isEnabled = outputReady
    share.isEnabled = outputReady
  }

  private fun showSettings(view: View) {
    val popup = PopupMenu(this, view)
    popup.menu.add(0, 1, 0, "GPU").isChecked = useGpu
    popup.menu.add(0, 2, 1, "CPU").isChecked = !useGpu
    popup.menu.setGroupCheckable(0, true, true)
    popup.setOnMenuItemClickListener { item ->
      useGpu = item.itemId == 1
      settings.edit().putBoolean("gpu", useGpu).apply()
      verifiedModel?.let { loadEngine(it) }
      true
    }
    popup.show()
  }

  private fun buildScreen() {
    val scroll = ScrollView(this).apply {
      setBackgroundColor(BACKGROUND)
      setOnApplyWindowInsetsListener { view, insets ->
        val bars = insets.getInsets(
          WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout() or WindowInsets.Type.ime()
        )
        view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
        insets
      }
    }
    val panel = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      setPadding(dp(20), dp(12), dp(20), dp(20))
      isFocusableInTouchMode = true
    }
    scroll.addView(panel)

    settingsButton = button("Settings") { showSettings(it) }
    val title = label("Offline Translator", 25, bold = true)
    panel.addView(row().apply {
      addView(title, LinearLayout.LayoutParams(0, WRAP, 1f))
      addView(settingsButton)
    })
    networkLabel = label("", 14).apply { setTextColor(ACCENT) }
    panel.addView(networkLabel)

    fromPicker = Spinner(this).apply {
      contentDescription = "Source language"
      adapter = languageAdapter(Language.entries)
      setSelection(Language.entries.indexOf(source))
    }
    val targets = TranslationPrompt.targetsFor(source)
    toPicker = Spinner(this).apply {
      contentDescription = "Target language"
      adapter = languageAdapter(targets)
      setSelection(targets.indexOf(target))
    }
    swap = button("Swap") { setLanguages(target, source) }
    panel.addView(row().apply {
      addView(picker("From", fromPicker), LinearLayout.LayoutParams(0, WRAP, 1f))
      addView(picker("To", toPicker), LinearLayout.LayoutParams(0, WRAP, 1f))
    }.apply { setPadding(0, dp(12), 0, 0) })
    panel.addView(swap, LinearLayout.LayoutParams(WRAP, WRAP).apply {
      gravity = Gravity.CENTER_HORIZONTAL
    })

    input = EditText(this).apply {
      hint = "Type or share text here"
      textSize = 18f
      setTextColor(INK)
      gravity = Gravity.TOP or Gravity.START
      inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
      imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
      minLines = 3
      maxLines = 6
      setHorizontallyScrolling(false)
      background = textBox()
      setPadding(dp(14), dp(12), dp(14), dp(12))
    }
    input.id = View.generateViewId()
    panel.addView(label("Original", 16, bold = true).apply { labelFor = input.id })
    panel.addView(input, LinearLayout.LayoutParams(MATCH, WRAP))
    translate = button("Translate") { translateInput() }.apply {
      backgroundTintList = ColorStateList(
        arrayOf(intArrayOf(-android.R.attr.state_enabled), intArrayOf()),
        intArrayOf(OUTLINE, ACCENT),
      )
      setTextColor(Color.WHITE)
    }
    val clipboard = getSystemService(ClipboardManager::class.java)
    panel.addView(row().apply {
      addView(button("Paste") {
        val clip = clipboard.primaryClip
        val text = if (clip != null && clip.itemCount > 0) clip.getItemAt(0).text else null
        if (text != null) fillInput(text)
        else {
          status.text = "Copy text to the clipboard first."
          refreshActions()
        }
      })
      addView(translate, LinearLayout.LayoutParams(0, WRAP, 1f))
    })

    panel.addView(label("Translation", 16, bold = true))
    output = label("", 18).apply {
      hint = "Your translation appears here"
      minLines = 3
      setTextIsSelectable(true)
      background = textBox()
      setPadding(dp(14), dp(12), dp(14), dp(12))
    }
    panel.addView(output, LinearLayout.LayoutParams(MATCH, WRAP))
    copy = button("Copy") {
      clipboard.setPrimaryClip(ClipData.newPlainText("Translation", output.text))
    }
    share = button("Share") {
      val send = Intent(Intent.ACTION_SEND).setType("text/plain")
        .putExtra(Intent.EXTRA_TEXT, output.text.toString())
      startActivity(Intent.createChooser(send, "Share translation"))
    }
    panel.addView(row().apply {
      addView(copy)
      addView(share)
    })

    status = label("", 15).apply { accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE }
    panel.addView(status)
    modelSize = label("Model download: 1.83 GB (%,d bytes)".format(Locale.US, ModelStore.MODEL.bytes), 15)
    panel.addView(modelSize)
    download = button("Download model") {
      if (operation == Operation.DOWNLOADING) {
        pauseDownload.set(true)
        status.text = "Pausing download…"
        refreshActions()
      } else {
        downloadModel()
      }
    }
    importLocal = button("Verify local file") { checkLocalModel() }
    panel.addView(row().apply {
      addView(download)
      addView(importLocal)
    })

    fromPicker.onItemSelectedListener = onSelection { position ->
      val selected = Language.entries[position]
      if (selected != source) {
        val validTargets = TranslationPrompt.targetsFor(selected)
        setLanguages(selected, target.takeIf { it in validTargets } ?: validTargets.first())
      }
    }
    toPicker.onItemSelectedListener = onSelection { position ->
      val validTargets = TranslationPrompt.targetsFor(source)
      validTargets.getOrNull(position)?.let { setLanguages(source, it) }
    }
    input.addTextChangedListener(object : TextWatcher {
      override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
      override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
      override fun afterTextChanged(s: Editable?) = onInputChanged()
    })
    setContentView(scroll)
    window.setDecorFitsSystemWindows(false)
    val lightBars = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
      WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
    window.insetsController?.setSystemBarsAppearance(lightBars, lightBars)
    panel.requestFocus()
    refreshActions()
  }

  private fun picker(name: String, spinner: Spinner) = LinearLayout(this).apply {
    orientation = LinearLayout.VERTICAL
    addView(label(name, 14))
    addView(spinner, LinearLayout.LayoutParams(MATCH, dp(48)))
  }

  private fun languageAdapter(languages: List<Language>) =
    ArrayAdapter(this, android.R.layout.simple_spinner_item, languages.map { it.displayName }).apply {
      setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
    }

  private fun onSelection(action: (Int) -> Unit) = object : AdapterView.OnItemSelectedListener {
    override fun onNothingSelected(parent: AdapterView<*>?) = Unit
    override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) =
      action(position)
  }

  private fun label(value: String, sp: Int, bold: Boolean = false) = TextView(this).apply {
    text = value
    textSize = sp.toFloat()
    setTextColor(INK)
    if (bold) setTypeface(typeface, Typeface.BOLD)
  }

  private fun row() = LinearLayout(this).apply { gravity = Gravity.CENTER_VERTICAL }

  private fun button(label: String, action: (View) -> Unit) = Button(this).apply {
    text = label
    isAllCaps = false
    setOnClickListener(action)
  }

  private fun textBox() = GradientDrawable().apply {
    setColor(Color.WHITE)
    setStroke(dp(1), OUTLINE)
    cornerRadius = dp(10).toFloat()
  }

  private fun dp(value: Int) = (value * resources.displayMetrics.density + 0.5f).toInt()

  companion object {
    private const val WRAP = LinearLayout.LayoutParams.WRAP_CONTENT
    private const val MATCH = LinearLayout.LayoutParams.MATCH_PARENT
    private val BACKGROUND = Color.rgb(246, 250, 249)
    private val INK = Color.rgb(22, 40, 38)
    private val ACCENT = Color.rgb(0, 101, 90)
    private val OUTLINE = Color.rgb(174, 194, 190)
    // Serializes native engine and model file operations across activity instances.
    private val WORKER = Executors.newSingleThreadExecutor()
  }
}
