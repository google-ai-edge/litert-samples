package com.google.googletensortpu.googleTensorTPUApp

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.Manifest
import android.content.pm.PackageManager
import androidx.core.app.ActivityCompat
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import java.io.IOException
import java.io.FileInputStream
import java.io.FileOutputStream
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.view.LayoutInflater
import android.view.inputmethod.InputMethodManager
import android.webkit.MimeTypeMap
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.CheckBox
import android.app.AlertDialog
import android.database.Cursor
import android.provider.OpenableColumns
import androidx.activity.result.ActivityResultLauncher
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.activity.enableEdgeToEdge
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents

class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "MainActivity"
    }

    private lateinit var chatAdapter: ChatAdapter
    private lateinit var sendButton: ImageView
    private lateinit var attachButton: ImageView
    private lateinit var selectedImageView: ImageView
    private lateinit var messageEditText: EditText
    private lateinit var modelSelectorButton: View
    private lateinit var textSelectedModel: TextView
    private lateinit var textBackendStatus: TextView
    private lateinit var textBenchmarkStats: TextView
    private lateinit var recyclerView: RecyclerView
    private lateinit var recordingIndicatorLayout: View
    private lateinit var stopRecordingButton: MaterialButton
    private lateinit var btnNewChat: ImageView
    private lateinit var modelLoadingBar: View
    private lateinit var emptyStateLayout: View
    private lateinit var emptyStateSubtitle: TextView
    private lateinit var attachmentsRow: View
    private lateinit var imageAttachmentContainer: View
    private lateinit var btnRemoveImage: ImageView
    private lateinit var audioAttachmentChip: View
    private lateinit var audioAttachmentLabel: TextView
    private lateinit var btnRemoveAudio: ImageView

    private val messagesList = mutableListOf<ChatMessage>()
    private var activeHistoryStartIndex = 0
    private var selectedImageBitmap: Bitmap? = null
    private var pendingImagePath: String? = null
    private var pendingAudioPath: String? = null

    private lateinit var modelResolver: ModelResolver
    private lateinit var liteRTLMManager: LiteRTLMManager
    private var selectedModel: ModelConfig? = null
    private var isGenerating = false
    private var isModelLoaded = false
    @Volatile
    private var pendingAttachmentJobs = 0
    @Volatile
    private var isCapturingPhoto = false

    private lateinit var cameraContainer: FrameLayout
    private lateinit var viewFinder: androidx.camera.view.PreviewView
    private lateinit var btnCancelCamera: ImageView
    private lateinit var btnCaptureCamera: ImageView
    private lateinit var btnSwitchCamera: ImageView

    private var imageCapture: androidx.camera.core.ImageCapture? = null
    private var lensFacing = androidx.camera.core.CameraSelector.LENS_FACING_BACK
    private lateinit var cameraExecutor: java.util.concurrent.ExecutorService

    private val pickMedia = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            pendingAttachmentJobs++
            updateSendButtonState()
            lifecycleScope.launch(Dispatchers.IO) {
                try {
                    val bitmap = loadBitmapFromUri(uri)
                    if (bitmap != null) {
                        val savedPath = writeBitmapToCacheSync(bitmap, "picked_image.jpg")
                        withContext(Dispatchers.Main) {
                            selectedImageBitmap = bitmap
                            pendingImagePath = savedPath
                            updateAttachmentPreviews()
                        }
                    } else {
                        withContext(Dispatchers.Main) {
                            Toast.makeText(this@MainActivity, "Failed to load image", Toast.LENGTH_SHORT).show()
                        }
                    }
                } finally {
                    withContext(Dispatchers.Main) {
                        pendingAttachmentJobs = (pendingAttachmentJobs - 1).coerceAtLeast(0)
                        updateSendButtonState()
                    }
                }
            }
        }
    }

    private val requestCameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
        if (isGranted) {
            showCamera()
        } else {
            Toast.makeText(this, "Camera permission denied", Toast.LENGTH_SHORT).show()
        }
    }

    private val pickAudio = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            copyUriToPendingAudioPath(uri)
        }
    }

    private val pickModelFile = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            showUploadModelDialog(uri)
        }
    }

    @Volatile
    private var isRecording = false
    @Volatile
    private var isFinalizingRecording = false
    @Volatile
    private var dictationPipeBroken = false
    private var recordingThread: Thread? = null
    private var speechRecognizer: SpeechRecognizer? = null
    private var dictationReadPfd: ParcelFileDescriptor? = null
    private var dictationWriteStream: ParcelFileDescriptor.AutoCloseOutputStream? = null
    private var dictationTextPrefix: String = ""

    private val requestRecordAudioPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
        if (isGranted) {
            toggleRecording()
        } else {
            Toast.makeText(this, "Microphone permission denied", Toast.LENGTH_SHORT).show()
        }
    }

    private fun toggleRecording() {
        if (isRecording) {
            isRecording = false
            isFinalizingRecording = true
            updateSendButtonState()
            Toast.makeText(this, "Stopping recording...", Toast.LENGTH_SHORT).show()
        } else if (!isFinalizingRecording) {
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                requestRecordAudioPermission.launch(Manifest.permission.RECORD_AUDIO)
                return
            }
            startRecording()
        }
    }

    private fun cleanupSpeechRecognizer() {
        dictationPipeBroken = true
        try {
            speechRecognizer?.destroy()
        } catch (_: Exception) {}
        speechRecognizer = null
        try {
            dictationWriteStream?.close()
        } catch (_: Exception) {}
        dictationWriteStream = null
        try {
            dictationReadPfd?.close()
        } catch (_: Exception) {}
        dictationReadPfd = null
    }

    private fun startLiveDictationPipe(sampleRate: Int): ParcelFileDescriptor.AutoCloseOutputStream? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            return null
        }
        cleanupSpeechRecognizer()
        val recognizer = try {
            when {
                SpeechRecognizer.isOnDeviceRecognitionAvailable(this) -> {
                    Log.i(TAG, "Using on-device SpeechRecognizer for live dictation")
                    SpeechRecognizer.createOnDeviceSpeechRecognizer(this)
                }
                SpeechRecognizer.isRecognitionAvailable(this) -> {
                    Log.i(TAG, "Using default SpeechRecognizer for live dictation")
                    SpeechRecognizer.createSpeechRecognizer(this)
                }
                else -> {
                    Log.w(TAG, "No SpeechRecognizer available; recording WAV only")
                    return null
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to create SpeechRecognizer: ${e.message}")
            return null
        }

        val pipe = try {
            ParcelFileDescriptor.createPipe()
        } catch (e: IOException) {
            Log.w(TAG, "Failed to create dictation pipe: ${e.message}")
            recognizer.destroy()
            return null
        }

        val readPfd = pipe[0]
        val writePfd = pipe[1]
        val writeStream = ParcelFileDescriptor.AutoCloseOutputStream(writePfd)
        dictationReadPfd = readPfd
        dictationWriteStream = writeStream
        dictationPipeBroken = false
        speechRecognizer = recognizer

        val existing = messageEditText.text.toString().trim()
        dictationTextPrefix = if (existing.isEmpty()) "" else "$existing "

        recognizer.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onEvent(eventType: Int, params: Bundle?) {}

            override fun onPartialResults(partialResults: Bundle?) {
                val partial = partialResults
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                if (!partial.isNullOrEmpty()) {
                    val combined = dictationTextPrefix + partial
                    messageEditText.setText(combined)
                    messageEditText.setSelection(combined.length)
                }
            }

            override fun onResults(results: Bundle?) {
                val finalText = results
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                if (!finalText.isNullOrEmpty()) {
                    val combined = dictationTextPrefix + finalText
                    messageEditText.setText(combined)
                    messageEditText.setSelection(combined.length)
                }
                cleanupSpeechRecognizer()
            }

            override fun onError(error: Int) {
                Log.w(TAG, "Live dictation SpeechRecognizer error: $error")
                // Close pipe immediately so AudioRecord never blocks; WAV recording continues normally
                dictationPipeBroken = true
                try {
                    dictationWriteStream?.close()
                } catch (_: Exception) {}
                dictationWriteStream = null
            }
        })

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, readPfd)
            putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
            putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
            putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, sampleRate)
        }

        return try {
            recognizer.startListening(intent)
            writeStream
        } catch (e: Exception) {
            Log.w(TAG, "Failed to start live dictation: ${e.message}")
            cleanupSpeechRecognizer()
            null
        }
    }

    private fun startRecording() {
        val sampleRate = 16000
        val channelConfig = AudioFormat.CHANNEL_IN_MONO
        val audioFormat = AudioFormat.ENCODING_PCM_16BIT
        val minBufferSize = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)
        val bufferSize = if (minBufferSize == AudioRecord.ERROR_BAD_VALUE || minBufferSize == AudioRecord.ERROR) {
            sampleRate * 2
        } else minBufferSize

        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            return
        }

        val audioRecord = AudioRecord(MediaRecorder.AudioSource.MIC, sampleRate, channelConfig, audioFormat, bufferSize)
        if (audioRecord.state != AudioRecord.STATE_INITIALIZED) {
            Toast.makeText(this, "Failed to initialize AudioRecord", Toast.LENGTH_SHORT).show()
            return
        }

        val tempWav = File(cacheDir, "mic_record.wav")
        val stagingWav = File(cacheDir, "mic_record_staging.wav")
        val pcmFile = File(cacheDir, "mic_record.pcm")
        pendingAudioPath = null
        isRecording = true
        isFinalizingRecording = false
        updateSendButtonState()

        // Start live on-device SpeechRecognizer fed via pipe from our single AudioRecord stream
        val livePipeOut = startLiveDictationPipe(sampleRate)

        recordingThread = Thread {
            try {
                FileOutputStream(pcmFile).use { os ->
                    val buffer = ByteArray(bufferSize)
                    audioRecord.startRecording()
                    runOnUiThread {
                        recordingIndicatorLayout.visibility = View.VISIBLE
                    }
                    while (isRecording) {
                        val read = audioRecord.read(buffer, 0, buffer.size)
                        if (read > 0) {
                            os.write(buffer, 0, read)
                            if (livePipeOut != null && !dictationPipeBroken) {
                                try {
                                    livePipeOut.write(buffer, 0, read)
                                    livePipeOut.flush()
                                } catch (e: IOException) {
                                    Log.w(TAG, "Live dictation pipe closed early: ${e.message}")
                                    dictationPipeBroken = true
                                }
                            }
                        }
                    }
                    os.flush()
                }
                // Close pipe EOF so SpeechRecognizer flushes final transcription immediately
                try {
                    livePipeOut?.close()
                } catch (_: Exception) {}

                audioRecord.stop()
                audioRecord.release()

                writeWavFile(pcmFile, stagingWav, sampleRate, 1, 16)
                pcmFile.delete()
                if (tempWav.exists()) tempWav.delete()
                if (!stagingWav.renameTo(tempWav)) {
                    stagingWav.copyTo(tempWav, overwrite = true)
                    stagingWav.delete()
                }

                runOnUiThread {
                    pendingAudioPath = tempWav.absolutePath
                    isFinalizingRecording = false
                    recordingIndicatorLayout.visibility = View.GONE
                    updateAttachmentPreviews()
                    updateSendButtonState()
                    Toast.makeText(this, "Recording ready", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Recording failed", e)
                try {
                    livePipeOut?.close()
                } catch (_: Exception) {}
                try {
                    audioRecord.release()
                } catch (_: Exception) {}
                runOnUiThread {
                    cleanupSpeechRecognizer()
                    recordingIndicatorLayout.visibility = View.GONE
                    isRecording = false
                    isFinalizingRecording = false
                    updateSendButtonState()
                }
            }
        }
        recordingThread?.start()
    }

    private fun writeWavFile(inPcm: File, outWav: File, sampleRate: Int, channels: Int, bitRate: Int) {
        val inStream = FileInputStream(inPcm)
        val outStream = FileOutputStream(outWav)
        val totalAudioLen = inStream.channel.size()
        val totalDataLen = totalAudioLen + 36
        val byteRate = sampleRate * channels * bitRate / 8

        val header = ByteArray(44)
        header[0] = 'R'.code.toByte(); header[1] = 'I'.code.toByte(); header[2] = 'F'.code.toByte(); header[3] = 'F'.code.toByte()
        header[4] = (totalDataLen and 0xff).toByte(); header[5] = ((totalDataLen shr 8) and 0xff).toByte()
        header[6] = ((totalDataLen shr 16) and 0xff).toByte(); header[7] = ((totalDataLen shr 24) and 0xff).toByte()
        header[8] = 'W'.code.toByte(); header[9] = 'A'.code.toByte(); header[10] = 'V'.code.toByte(); header[11] = 'E'.code.toByte()
        header[12] = 'f'.code.toByte(); header[13] = 'm'.code.toByte(); header[14] = 't'.code.toByte(); header[15] = ' '.code.toByte()
        header[16] = 16; header[17] = 0; header[18] = 0; header[19] = 0
        header[20] = 1; header[21] = 0
        header[22] = channels.toByte(); header[23] = 0
        header[24] = (sampleRate and 0xff).toByte(); header[25] = ((sampleRate shr 8) and 0xff).toByte()
        header[26] = ((sampleRate shr 16) and 0xff).toByte(); header[27] = ((sampleRate shr 24) and 0xff).toByte()
        header[28] = (byteRate and 0xff).toByte(); header[29] = ((byteRate shr 8) and 0xff).toByte()
        header[30] = ((byteRate shr 16) and 0xff).toByte(); header[31] = ((byteRate shr 24) and 0xff).toByte()
        header[32] = (channels * bitRate / 8).toByte(); header[33] = 0
        header[34] = bitRate.toByte(); header[35] = 0
        header[36] = 'd'.code.toByte(); header[37] = 'a'.code.toByte(); header[38] = 't'.code.toByte(); header[39] = 'a'.code.toByte()
        header[40] = (totalAudioLen and 0xff).toByte(); header[41] = ((totalAudioLen shr 8) and 0xff).toByte()
        header[42] = ((totalAudioLen shr 16) and 0xff).toByte(); header[43] = ((totalAudioLen shr 24) and 0xff).toByte()

        outStream.write(header, 0, 44)
        val data = ByteArray(4096)
        var read: Int
        while (inStream.read(data).also { read = it } != -1) {
            outStream.write(data, 0, read)
        }
        inStream.close()
        outStream.close()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)

        try {
            System.load("/vendor/lib64/libedgetpu_litert.so")
            Log.i("MainActivity", "Successfully loaded libedgetpu_litert.so directly!")
            System.load("/vendor/lib64/libedgetpu_util.so")
            Log.i("MainActivity", "Successfully loaded libedgetpu_util.so directly!")
        } catch (e: Throwable) {
            Log.e("MainActivity", "FAILED TO LOAD library: ${e.message}", e)
        }

        ModelResolver.loadCustomModels(this)
        modelResolver = ModelResolver(this)
        liteRTLMManager = LiteRTLMManager.getInstance(this)

        setContentView(R.layout.activity_main)

        recyclerView = findViewById(R.id.chatRecyclerView)
        messageEditText = findViewById(R.id.messageEditText)
        sendButton = findViewById(R.id.sendButton)
        attachButton = findViewById(R.id.attachButton)
        selectedImageView = findViewById(R.id.selectedImageView)
        modelSelectorButton = findViewById(R.id.modelSelectorButton)
        textSelectedModel = findViewById(R.id.textSelectedModel)
        textBackendStatus = findViewById(R.id.textBackendStatus)
        textBenchmarkStats = findViewById(R.id.textBenchmarkStats)
        recordingIndicatorLayout = findViewById(R.id.recordingIndicatorLayout)
        stopRecordingButton = findViewById(R.id.stopRecordingButton)
        btnNewChat = findViewById(R.id.btnNewChat)
        modelLoadingBar = findViewById(R.id.modelLoadingBar)
        emptyStateLayout = findViewById(R.id.emptyStateLayout)
        emptyStateSubtitle = findViewById(R.id.emptyStateSubtitle)
        attachmentsRow = findViewById(R.id.attachmentsRow)
        imageAttachmentContainer = findViewById(R.id.imageAttachmentContainer)
        btnRemoveImage = findViewById(R.id.btnRemoveImage)
        audioAttachmentChip = findViewById(R.id.audioAttachmentChip)
        audioAttachmentLabel = findViewById(R.id.audioAttachmentLabel)
        btnRemoveAudio = findViewById(R.id.btnRemoveAudio)

        btnRemoveImage.setOnClickListener {
            selectedImageBitmap = null
            pendingImagePath = null
            updateAttachmentPreviews()
        }

        btnRemoveAudio.setOnClickListener {
            pendingAudioPath = null
            updateAttachmentPreviews()
        }

        btnNewChat.setOnClickListener {
            startNewChat()
        }

        stopRecordingButton.setOnClickListener {
            toggleRecording()
        }

        onBackPressedDispatcher.addCallback(this, object : androidx.activity.OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (::cameraContainer.isInitialized && cameraContainer.visibility == View.VISIBLE) {
                    hideCamera()
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })

        cameraExecutor = java.util.concurrent.Executors.newSingleThreadExecutor()

        cameraContainer = findViewById(R.id.cameraContainer)
        viewFinder = findViewById(R.id.viewFinder)
        btnCancelCamera = findViewById(R.id.btnCancelCamera)
        btnCaptureCamera = findViewById(R.id.btnCaptureCamera)
        btnSwitchCamera = findViewById(R.id.btnSwitchCamera)

        btnCancelCamera.setOnClickListener {
            hideCamera()
        }

        btnCaptureCamera.setOnClickListener {
            takePhoto()
        }

        btnSwitchCamera.setOnClickListener {
            lensFacing = if (lensFacing == androidx.camera.core.CameraSelector.LENS_FACING_BACK) {
                androidx.camera.core.CameraSelector.LENS_FACING_FRONT
            } else {
                androidx.camera.core.CameraSelector.LENS_FACING_BACK
            }
            startCamera()
        }

        if (savedInstanceState != null) {
            pendingImagePath = savedInstanceState.getString("pendingImagePath")
            pendingAudioPath = savedInstanceState.getString("pendingAudioPath")
            
            val texts = savedInstanceState.getStringArray("chatTexts")
            val isUsers = savedInstanceState.getBooleanArray("chatIsUsers")
            val audioPaths = savedInstanceState.getStringArray("chatAudioPaths")
            val imagePaths = savedInstanceState.getStringArray("chatImagePaths")
            if (texts != null && isUsers != null && texts.size == isUsers.size) {
                for (i in texts.indices) {
                    val audioPath = audioPaths?.get(i)?.takeIf { it.isNotEmpty() }
                    val imagePath = imagePaths?.get(i)?.takeIf { it.isNotEmpty() }
                    val bitmap = if (imagePath != null) {
                        try {
                            BitmapFactory.decodeFile(imagePath)
                        } catch (e: Exception) {
                            Log.e(TAG, "Failed to restore message bitmap from: $imagePath", e)
                            null
                        }
                    } else {
                        null
                    }
                    messagesList.add(ChatMessage(texts[i], isUsers[i], bitmap, audioPath, imagePath))
                }
            }
            val selectedModelId = savedInstanceState.getString("selectedModelId")
            if (selectedModelId != null) {
                ModelResolver.AVAILABLE_MODELS.find { it.id == selectedModelId }?.let {
                    selectedModel = it
                }
            }
            
            pendingImagePath?.let { path ->
                lifecycleScope.launch(Dispatchers.IO) {
                    val bitmap = BitmapFactory.decodeFile(path)
                    if (bitmap != null) {
                        withContext(Dispatchers.Main) {
                            selectedImageBitmap = bitmap
                            updateAttachmentPreviews()
                        }
                    }
                }
            }

            if (pendingAudioPath != null) {
                updateAttachmentPreviews()
            }
        }

        setupRecyclerView()
        setupModelSelector()
        setupInput()

        // Handle Status Bar padding for edge-to-edge immersive layout
        val headerBar = findViewById<View>(R.id.headerBar)
        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(headerBar) { view, windowInsets ->
            val insets = windowInsets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars())
            val originalPaddingTop = view.tag as? Int ?: view.paddingTop.also { view.tag = it }
            view.setPadding(
                view.paddingLeft,
                originalPaddingTop + insets.top,
                view.paddingRight,
                view.paddingBottom
            )
            windowInsets
        }

        // Handle Navigation Bar margin for edge-to-edge layout
        val inputCard = findViewById<View>(R.id.inputCard)
        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(inputCard) { view, windowInsets ->
            val insets = windowInsets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars() or androidx.core.view.WindowInsetsCompat.Type.ime())
            val params = view.layoutParams as android.view.ViewGroup.MarginLayoutParams
            val originalMarginBottom = view.tag as? Int ?: params.bottomMargin.also { view.tag = it }
            params.bottomMargin = originalMarginBottom + insets.bottom
            view.layoutParams = params
            windowInsets
        }

        // Apply system bar insets to full-screen camera overlay controls
        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(btnCancelCamera) { view, windowInsets ->
            val insets = windowInsets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars())
            val params = view.layoutParams as android.view.ViewGroup.MarginLayoutParams
            val originalTop = view.tag as? Int ?: params.topMargin.also { view.tag = it }
            params.topMargin = originalTop + insets.top
            view.layoutParams = params
            windowInsets
        }
        val cameraBottomControls = findViewById<View>(R.id.cameraBottomControls)
        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(cameraBottomControls) { view, windowInsets ->
            val insets = windowInsets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars())
            val originalBottom = view.tag as? Int ?: view.paddingBottom.also { view.tag = it }
            view.setPadding(view.paddingLeft, view.paddingTop, view.paddingRight, originalBottom + insets.bottom)
            windowInsets
        }

        updateEmptyStateVisibility()
        checkAndInitializeModel()
    }

    private fun setupRecyclerView() {
        chatAdapter = ChatAdapter(messagesList)
        recyclerView.adapter = chatAdapter
        // Disable item animations so 30Hz streaming updates never accumulate move/translationY gaps
        recyclerView.itemAnimator = null
        recyclerView.layoutManager = LinearLayoutManager(this).apply {
            stackFromEnd = false
        }
    }

    private fun scrollChatToBottom() {
        recyclerView.post {
            val scrollRange = recyclerView.computeVerticalScrollRange()
            val scrollExtent = recyclerView.computeVerticalScrollExtent()
            val scrollOffset = recyclerView.computeVerticalScrollOffset()
            val delta = scrollRange - scrollExtent - scrollOffset
            if (delta > 0) {
                recyclerView.scrollBy(0, delta)
            }
        }
    }

    private fun updateModelSelectorLabel() {
        if (::textSelectedModel.isInitialized) {
            textSelectedModel.text = selectedModel?.name
                ?: if (ModelResolver.AVAILABLE_MODELS.isEmpty()) "Import model…" else "Select model…"
        }
    }

    private fun setupModelSelector() {
        if (selectedModel == null && ModelResolver.AVAILABLE_MODELS.isNotEmpty()) {
            selectedModel = ModelResolver.AVAILABLE_MODELS.first()
        }
        updateModelSelectorLabel()
        modelSelectorButton.setOnClickListener {
            if (!isGenerating && !isRecording && !isFinalizingRecording && pendingAttachmentJobs == 0) {
                hideKeyboard()
                showModelPickerSheet()
            }
        }
    }

    private fun showModelPickerSheet() {
        val sheet = com.google.android.material.bottomsheet.BottomSheetDialog(this)
        val view = layoutInflater.inflate(R.layout.sheet_model_picker, null)
        sheet.setContentView(view)
        (view.parent as? View)?.setBackgroundColor(android.graphics.Color.TRANSPARENT)
        sheet.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
        sheet.behavior.skipCollapsed = true

        val container = view.findViewById<android.widget.LinearLayout>(R.id.sheetModelsContainer)
        val emptyText = view.findViewById<TextView>(R.id.sheetEmptyModelsText)
        val btnImport = view.findViewById<TextView>(R.id.btnImportNewModel)

        fun populateRows() {
            container.removeAllViews()
            val models = ModelResolver.AVAILABLE_MODELS
            emptyText.visibility = if (models.isEmpty()) View.VISIBLE else View.GONE

            for (model in models) {
                val row = layoutInflater.inflate(R.layout.item_model_sheet_row, container, false)
                val nameTv = row.findViewById<TextView>(R.id.modelRowName)
                val metaTv = row.findViewById<TextView>(R.id.modelRowMeta)
                val checkIv = row.findViewById<ImageView>(R.id.modelRowCheck)
                val deleteIv = row.findViewById<ImageView>(R.id.modelRowDelete)

                nameTv.text = model.name
                val caps = buildList {
                    add(formatBackendLabel(model.preferredBackend))
                    if (model.supportsImage) add("Vision")
                    if (model.supportsAudio) add("Audio")
                    add("${model.maxContext} ctx")
                }.joinToString("  ·  ")
                metaTv.text = caps

                val isSelected = selectedModel?.id == model.id
                checkIv.visibility = if (isSelected) View.VISIBLE else View.GONE

                row.setOnClickListener {
                    sheet.dismiss()
                    if (model.id != selectedModel?.id) {
                        switchModel(model)
                        updateModelSelectorLabel()
                    }
                }

                deleteIv.setOnClickListener {
                    com.google.android.material.dialog.MaterialAlertDialogBuilder(this)
                        .setTitle("Remove Model")
                        .setMessage("Delete ${model.name} from the app? (Your original file in Downloads stays untouched.)")
                        .setPositiveButton("Delete") { _, _ ->
                            ModelResolver.deleteCustomModel(this, model)
                            if (selectedModel?.id == model.id) {
                                liteRTLMManager.cleanup()
                                System.gc()
                                selectedModel = ModelResolver.AVAILABLE_MODELS.firstOrNull()
                                messagesList.clear()
                                chatAdapter.notifyDataSetChanged()
                                clearAttachments()
                                updateModelSelectorLabel()
                                checkAndInitializeModel()
                            } else {
                                updateModelSelectorLabel()
                            }
                            populateRows()
                            Toast.makeText(this, "Model removed", Toast.LENGTH_SHORT).show()
                        }
                        .setNegativeButton("Cancel", null)
                        .show()
                }

                container.addView(row)
            }
        }

        populateRows()

        btnImport.setOnClickListener {
            sheet.dismiss()
            pickModelFile.launch(arrayOf("*/*"))
        }

        sheet.show()
    }

    private fun setupInput() {
        attachButton.setOnClickListener {
            if (!isGenerating && selectedModel != null) {
                val popup = androidx.appcompat.widget.PopupMenu(this, attachButton)
                val imageInput = popup.menu.add(0, 1, 0, "Image Input")
                val cameraInput = popup.menu.add(0, 2, 0, "Camera")
                val audioInput = popup.menu.add(0, 3, 0, "Audio File Input")
                val micInput = popup.menu.add(0, 4, 0, "Mic Option")

                val supportsImage = selectedModel?.supportsImage == true
                val supportsAudio = selectedModel?.supportsAudio == true
                
                imageInput.isEnabled = supportsImage
                cameraInput.isEnabled = supportsImage
                audioInput.isEnabled = supportsAudio
                micInput.isEnabled = supportsAudio
                
                popup.setOnMenuItemClickListener { item ->
                    when (item.itemId) {
                        1 -> pickMedia.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                        2 -> {
                            checkCameraPermissionAndStart()
                        }
                        3 -> pickAudio.launch("audio/*")
                        4 -> toggleRecording()
                    }
                    true
                }
                popup.show()
            }
        }

        sendButton.setOnClickListener {
            val query = messageEditText.text.toString().trim()
            if (query.isNotEmpty() || selectedImageBitmap != null || pendingAudioPath != null) {
                sendMessage(query)
            }
        }
    }

    private fun updateSendButtonState() {
        val busyWithMedia = isRecording || isFinalizingRecording || pendingAttachmentJobs > 0
        val canSend = !isGenerating && isModelLoaded && selectedModel != null && !busyWithMedia
        sendButton.isEnabled = canSend
        sendButton.alpha = if (canSend) 1.0f else 0.45f

        val canAttach = !isGenerating && isModelLoaded && selectedModel != null && !busyWithMedia
        attachButton.isEnabled = canAttach
        attachButton.alpha = if (canAttach) 1.0f else 0.45f

        if (::modelSelectorButton.isInitialized) {
            val canSwitch = !isGenerating && !busyWithMedia
            modelSelectorButton.isEnabled = canSwitch
            modelSelectorButton.alpha = if (canSwitch) 1.0f else 0.5f
        }
        if (::btnNewChat.isInitialized) {
            val canReset = !isGenerating && !busyWithMedia && selectedModel != null
            btnNewChat.isEnabled = canReset
            btnNewChat.alpha = if (canReset) 1.0f else 0.45f
        }
    }

    private fun updateEmptyStateVisibility() {
        if (::emptyStateLayout.isInitialized) {
            emptyStateLayout.visibility = if (messagesList.isEmpty()) View.VISIBLE else View.GONE
        }
    }

    private fun updateAttachmentPreviews() {
        val hasImage = selectedImageBitmap != null
        val hasAudio = pendingAudioPath != null
        if (::selectedImageView.isInitialized) {
            if (hasImage) {
                selectedImageView.setImageBitmap(selectedImageBitmap)
                selectedImageView.visibility = View.VISIBLE
            } else {
                selectedImageView.setImageDrawable(null)
                selectedImageView.visibility = View.GONE
            }
        }
        if (::imageAttachmentContainer.isInitialized) {
            imageAttachmentContainer.visibility = if (hasImage) View.VISIBLE else View.GONE
        }
        if (::audioAttachmentChip.isInitialized) {
            audioAttachmentChip.visibility = if (hasAudio) View.VISIBLE else View.GONE
            if (hasAudio && ::audioAttachmentLabel.isInitialized) {
                val fileName = File(pendingAudioPath!!).name
                audioAttachmentLabel.text = if (fileName == "mic_record.wav") "Voice clip ready" else fileName
            }
        }
        if (::attachmentsRow.isInitialized) {
            attachmentsRow.visibility = if (hasImage || hasAudio) View.VISIBLE else View.GONE
        }
    }

    private fun startNewChat() {
        if (isGenerating || isRecording || isFinalizingRecording) return
        val model = selectedModel ?: return
        chatAdapter.releaseMediaPlayer()
        messagesList.clear()
        chatAdapter.notifyDataSetChanged()
        activeHistoryStartIndex = 0
        clearAttachments()
        updateEmptyStateVisibility()
        textBenchmarkStats.text = "TTFT: --  ·  -- t/s  ·  ctx: 0/${model.maxContext}"

        if (isModelLoaded) {
            lifecycleScope.launch {
                val ok = liteRTLMManager.resetConversation(systemPrompt = model.systemPrompt)
                if (!ok) {
                    initializeEngine(model)
                } else {
                    Toast.makeText(this@MainActivity, "Started new chat", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun formatBackendLabel(backend: String?): String {
        return when (backend?.uppercase()) {
            null, "", "NPU", "TPU" -> "TPU"
            else -> backend.uppercase()
        }
    }

    private fun checkAndInitializeModel() {
        val model = selectedModel
        if (model == null) {
            if (::emptyStateSubtitle.isInitialized) {
                emptyStateSubtitle.text = "Select or upload a LiteRT-LM model above to start chatting on Google Tensor TPU."
            }
            updateEmptyStateVisibility()
            isModelLoaded = false
            updateSendButtonState()
            return
        }

        if (modelResolver.isModelAvailable(model)) {
            initializeEngine(model)
        } else {
            addSystemMessage("Model files not found for: ${model.name}.\nPlease push ${model.filename} to ${getExternalFilesDir(null)?.absolutePath}")
            isModelLoaded = false
            updateSendButtonState()
        }
    }

    private fun initializeEngine(model: ModelConfig) {
        activeHistoryStartIndex = 0
        lifecycleScope.launch {
            isModelLoaded = false
            updateSendButtonState()
            if (::modelLoadingBar.isInitialized) modelLoadingBar.visibility = View.VISIBLE
            textBackendStatus.text = "..."
            textBenchmarkStats.text = "Loading ${model.name}…"
            if (::emptyStateSubtitle.isInitialized) {
                emptyStateSubtitle.text = "Initializing ${model.name} on Google Tensor…"
            }
            
            val startTime = System.currentTimeMillis()
            val modelPath = withContext(Dispatchers.IO) {
                modelResolver.resolveModelPath(model)
            }
            
            val history = getConversationHistoryMessages()
            val result = liteRTLMManager.initialize(
                modelPath = modelPath,
                systemPrompt = model.systemPrompt,
                preferredBackend = model.preferredBackend,
                supportsImage = model.supportsImage,
                supportsAudio = model.supportsAudio,
                maxContext = model.maxContext,
                initialMessages = history.takeIf { it.isNotEmpty() }
            )
            
            val loadTime = System.currentTimeMillis() - startTime
            if (::modelLoadingBar.isInitialized) modelLoadingBar.visibility = View.GONE
            
            if (result.isSuccess) {
                val backend = liteRTLMManager.getActiveBackendName()
                val displayBackend = formatBackendLabel(backend)
                textBackendStatus.text = displayBackend
                textBenchmarkStats.text = "Loaded in ${loadTime}ms  ·  ctx: 0/${model.maxContext}"
                
                // Subtle tonal badge colors (Material 3 dark tonal surface + high-contrast text)
                val (bgColor, textColor) = when (displayBackend) {
                    "TPU" -> 0xFF112820.toInt() to 0xFF6EE7B7.toInt()
                    "GPU" -> 0xFF142338.toInt() to 0xFF93C5FD.toInt()
                    else -> 0xFF202328.toInt() to 0xFF9AA0A6.toInt()
                }
                textBackendStatus.backgroundTintList = android.content.res.ColorStateList.valueOf(bgColor)
                textBackendStatus.setTextColor(textColor)
                if (::emptyStateSubtitle.isInitialized) {
                    emptyStateSubtitle.text = "${model.name} ready on $displayBackend. Ask anything with text, camera, or voice."
                }
                isModelLoaded = true
                updateSendButtonState()
            } else {
                val error = result.exceptionOrNull()?.message ?: "Unknown error"
                textBackendStatus.text = "ERR"
                textBackendStatus.backgroundTintList = android.content.res.ColorStateList.valueOf(0xFF2C1618.toInt())
                textBackendStatus.setTextColor(0xFFFCA5A5.toInt())
                textBenchmarkStats.text = "Init Failed"
                addSystemMessage("Failed to load model: $error")
                Toast.makeText(this@MainActivity, "Initialization failed", Toast.LENGTH_LONG).show()
                isModelLoaded = false
                updateSendButtonState()
            }
        }
    }

    private fun switchModel(modelConfig: ModelConfig) {
        if (isGenerating) return
        activeHistoryStartIndex = 0
        selectedModel = modelConfig
        liteRTLMManager.cleanup()
        System.gc()
        messagesList.clear()
        chatAdapter.notifyDataSetChanged()
        clearAttachments()
        checkAndInitializeModel()
    }

    private fun sendMessage(text: String) {
        if (isGenerating) return
        if (isRecording || isFinalizingRecording) {
            Toast.makeText(this@MainActivity, "Wait for recording to finish", Toast.LENGTH_SHORT).show()
            return
        }
        isGenerating = true
        updateSendButtonState()

        val imagePath = pendingImagePath
        val audioPath = pendingAudioPath

        val uniqueImagePath = copyToUniqueSentFile(imagePath, "sent_image")
        val uniqueAudioPath = copyToUniqueSentFile(audioPath, "sent_audio")

        val extractVoiceTranscript = uniqueAudioPath != null && text.isBlank()
        val modelPrompt = when {
            extractVoiceTranscript && uniqueImagePath != null ->
                "Listen to the audio and look at the image. Reply in this exact format:\n" +
                    "TRANSCRIPT: <exact words spoken in the audio>\n" +
                    "ANSWER:\n" +
                    "<your direct, helpful answer to the speaker's question about the image>"
            extractVoiceTranscript ->
                "Listen to the audio. Reply in this exact format:\n" +
                    "TRANSCRIPT: <exact words spoken in the audio>\n" +
                    "ANSWER:\n" +
                    "<your direct, helpful answer or response to what the speaker said>"
            uniqueImagePath != null && text.isBlank() ->
                "Respond to any question or text in this image, or briefly describe what you see."
            else -> text
        }

        val userMsgIndex = messagesList.size
        val initialUserDisplayText = if (extractVoiceTranscript) "Transcribing…" else text
        val userMsg = ChatMessage(initialUserDisplayText, true, selectedImageBitmap, uniqueAudioPath, uniqueImagePath)
        messagesList.add(userMsg)
        chatAdapter.notifyItemInserted(userMsgIndex)
        updateEmptyStateVisibility()
        scrollChatToBottom()

        val assistantMsgIndex = messagesList.size
        val assistantMsg = ChatMessage("", false)
        messagesList.add(assistantMsg)
        chatAdapter.notifyItemInserted(assistantMsgIndex)
        scrollChatToBottom()

        clearAttachments()
        hideKeyboard()

        var startTime = System.currentTimeMillis()
        val requestStartTime = startTime

        lifecycleScope.launch {
            var failed = false
            val flow = if (uniqueImagePath != null || uniqueAudioPath != null) {
                liteRTLMManager.sendMultimodalMessage(modelPrompt, imagePath = uniqueImagePath, audioPath = uniqueAudioPath)
            } else {
                liteRTLMManager.sendMessage(modelPrompt)
            }

            collectInferenceFlow(
                flow = flow,
                text = modelPrompt,
                assistantMsgIndex = assistantMsgIndex,
                voiceUserMsgIndex = if (extractVoiceTranscript) userMsgIndex else null,
                startTime = startTime,
                requestStartTime = requestStartTime,
                onFailure = { e ->
                    Log.w(TAG, "Primary inference failed, attempting auto-recovery: ${e.message}")
                    failed = true
                    refreshSessionAndRetry(
                        text = modelPrompt,
                        imagePath = uniqueImagePath,
                        audioPath = uniqueAudioPath,
                        assistantMsgIndex = assistantMsgIndex,
                        voiceUserMsgIndex = if (extractVoiceTranscript) userMsgIndex else null
                    )
                }
            )

            if (!failed) {
                isGenerating = false
                updateSendButtonState()
            }
        }
    }

    private fun estimateMessageTokens(msg: ChatMessage): Int {
        var tokens = msg.text.length / 4 + 1
        if (msg.imagePath != null) tokens += 512
        if (msg.audioPath != null) tokens += 256
        return tokens
    }

    private fun getTrimmedConversationHistory(maxBudgetTokens: Int): List<com.google.ai.edge.litertlm.Message> {
        val historyItems = mutableListOf<ChatMessage>()
        val limitIndex = messagesList.size - 2
        for (i in 0 until limitIndex) {
            historyItems.add(messagesList[i])
        }
        
        var totalTokens = (selectedModel?.systemPrompt?.length ?: 0) / 4 + 1
        val keptItems = java.util.ArrayList<ChatMessage>()
        
        var i = historyItems.size - 1
        while (i >= 0) {
            val assistantMsg = historyItems[i]
            if (!assistantMsg.isUser && i > 0) {
                val userMsg = historyItems[i - 1]
                if (userMsg.isUser) {
                    val pairTokens = estimateMessageTokens(userMsg) + estimateMessageTokens(assistantMsg)
                    if (totalTokens + pairTokens <= maxBudgetTokens) {
                        totalTokens += pairTokens
                        keptItems.add(0, assistantMsg)
                        keptItems.add(0, userMsg)
                    } else {
                        break
                    }
                }
                i -= 2
            } else {
                val singleTokens = estimateMessageTokens(assistantMsg)
                if (totalTokens + singleTokens <= maxBudgetTokens) {
                    totalTokens += singleTokens
                    keptItems.add(0, assistantMsg)
                } else {
                    break
                }
                i -= 1
            }
        }
        
        activeHistoryStartIndex = limitIndex - keptItems.size
        Log.i(TAG, "Sliding window optimized: kept ${keptItems.size} messages in model context. Start index set to $activeHistoryStartIndex")
        
        val history = mutableListOf<com.google.ai.edge.litertlm.Message>()
        for (msg in keptItems) {
            if (msg.isUser) {
                val parts = mutableListOf<Content>()
                msg.imagePath?.let { path ->
                    if (File(path).exists()) {
                        parts.add(Content.ImageFile(path))
                    }
                }
                msg.audioPath?.let { path ->
                    if (File(path).exists()) {
                        parts.add(Content.AudioFile(path))
                    }
                }
                if (msg.text.isNotBlank()) {
                    parts.add(Content.Text(msg.text))
                }
                if (parts.isNotEmpty()) {
                    history.add(
                        com.google.ai.edge.litertlm.Message.user(
                            Contents.of(*parts.toTypedArray())
                        )
                    )
                }
            } else {
                if (msg.text.isNotEmpty() && !msg.text.startsWith("Error:") && !msg.text.startsWith("No response")) {
                    history.add(
                        com.google.ai.edge.litertlm.Message.model(msg.text)
                    )
                }
            }
        }
        return history
    }

    private data class VoiceStreamParse(
        val waitingForHeader: Boolean,
        val matchedFormat: Boolean,
        val transcript: String?,
        val answer: String?
    )

    // Match only horizontal spaces after TRANSCRIPT: so a newline before ANSWER: is preserved
    private val transcriptHeaderRegex = Regex("^[ \\t]*(?:\\*\\*)?TRANSCRIPT(?:\\*\\*)?[ \\t]*:[ \\t]*", RegexOption.IGNORE_CASE)
    private val answerMarkerRegex = Regex("(?:^|\\r?\\n)[ \\t]*(?:\\*\\*)?ANSWER(?:\\*\\*)?[ \\t]*:[ \\t]*(?:\\r?\\n)?", RegexOption.IGNORE_CASE)
    private val leadingAnswerRegex = Regex("^\\s*(?:\\*\\*)?ANSWER(?:\\*\\*)?[ \\t]*:[ \\t]*(?:\\r?\\n)?", RegexOption.IGNORE_CASE)

    private fun parseVoiceStream(raw: String): VoiceStreamParse {
        val trimmedStart = raw.trimStart()
        val headerMatch = transcriptHeaderRegex.find(trimmedStart)
        if (headerMatch == null) {
            // Also catch responses starting directly with "ANSWER:" (without TRANSCRIPT:)
            val directAnswerMatch = leadingAnswerRegex.find(trimmedStart)
            if (directAnswerMatch != null) {
                val rawAnswer = trimmedStart.substring(directAnswerMatch.range.last + 1).trimStart()
                return VoiceStreamParse(
                    waitingForHeader = false,
                    matchedFormat = true,
                    transcript = null,
                    answer = rawAnswer
                )
            }
            val cleaned = trimmedStart.removePrefix("**")
            val couldStillMatch =
                (cleaned.length < "TRANSCRIPT:".length && "TRANSCRIPT:".startsWith(cleaned, ignoreCase = true)) ||
                    (cleaned.length < "ANSWER:".length && "ANSWER:".startsWith(cleaned, ignoreCase = true))
            return VoiceStreamParse(
                waitingForHeader = couldStillMatch,
                matchedFormat = false,
                transcript = null,
                answer = null
            )
        }

        val afterHeader = trimmedStart.substring(headerMatch.range.last + 1)
        val answerMatch = answerMarkerRegex.find(afterHeader)
        return if (answerMatch != null) {
            val rawTranscript = afterHeader.substring(0, answerMatch.range.first)
                .trim()
                .removeSurrounding("**")
                .removeSurrounding("\"")
                .trim()
            val rawAnswer = afterHeader.substring(answerMatch.range.last + 1).trimStart()
            VoiceStreamParse(
                waitingForHeader = false,
                matchedFormat = true,
                transcript = rawTranscript,
                answer = rawAnswer
            )
        } else {
            val rawTranscript = afterHeader
                .lineSequence()
                .firstOrNull()
                ?.trim()
                ?.removeSurrounding("**")
                ?.removeSurrounding("\"")
                ?.trim()
                .orEmpty()
            VoiceStreamParse(
                waitingForHeader = false,
                matchedFormat = true,
                transcript = rawTranscript,
                answer = null
            )
        }
    }

    private suspend fun collectInferenceFlow(
        flow: kotlinx.coroutines.flow.Flow<String>,
        text: String,
        assistantMsgIndex: Int,
        voiceUserMsgIndex: Int? = null,
        startTime: Long,
        requestStartTime: Long,
        onFailure: suspend (Throwable) -> Unit
    ) {
        var firstTokenReceived = false
        var currentStartTime = startTime
        var ttft: Long = 0
        var tokenCount = 0
        var fullResponse = ""
        
        flow.catch { e ->
            onFailure(e)
        }.collect { chunk ->
            if (chunk.isEmpty()) return@collect
            if (!firstTokenReceived) {
                ttft = System.currentTimeMillis() - currentStartTime
                firstTokenReceived = true
                currentStartTime = System.currentTimeMillis()
            }
            
            fullResponse += chunk
            tokenCount = fullResponse.length / 4 + 1

            val wasAtBottom = !recyclerView.canScrollVertically(1)
            val parsed = parseVoiceStream(fullResponse)
            if (voiceUserMsgIndex != null && voiceUserMsgIndex in messagesList.indices) {
                if (parsed.matchedFormat) {
                    val userText = parsed.transcript?.takeIf { it.isNotEmpty() } ?: "Transcribing…"
                    if (messagesList[voiceUserMsgIndex].text != userText) {
                        messagesList[voiceUserMsgIndex] = messagesList[voiceUserMsgIndex].copy(text = userText)
                        chatAdapter.notifyItemChanged(voiceUserMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                    }
                    messagesList[assistantMsgIndex] = ChatMessage(parsed.answer ?: "", false)
                    chatAdapter.notifyItemChanged(assistantMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                } else if (!parsed.waitingForHeader) {
                    if (messagesList[voiceUserMsgIndex].text == "Transcribing…") {
                        messagesList[voiceUserMsgIndex] = messagesList[voiceUserMsgIndex].copy(text = "")
                        chatAdapter.notifyItemChanged(voiceUserMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                    }
                    messagesList[assistantMsgIndex] = ChatMessage(fullResponse, false)
                    chatAdapter.notifyItemChanged(assistantMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                }
            } else {
                // Guard against the model mimicking TRANSCRIPT:/ANSWER: from an earlier audio-file turn
                val displayText = when {
                    parsed.matchedFormat -> parsed.answer ?: ""
                    parsed.waitingForHeader -> ""
                    else -> fullResponse
                }
                messagesList[assistantMsgIndex] = ChatMessage(displayText, false)
                chatAdapter.notifyItemChanged(assistantMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
            }
            if (wasAtBottom) {
                scrollChatToBottom()
            }
            
            val elapsed = (System.currentTimeMillis() - currentStartTime) / 1000.0
            val speed = if (elapsed > 0) String.format("%.1f", tokenCount / elapsed) else "0"
            val estimatedContext = getConversationHistoryTokens() + tokenCount
            val maxContext = selectedModel?.maxContext ?: 2048
            
            val ttftStr = if (firstTokenReceived) "${ttft}ms" else "Calculating..."
            val totalElapsed = (System.currentTimeMillis() - requestStartTime) / 1000.0
            val totalStr = String.format("%.1f s", totalElapsed)
            
            textBenchmarkStats.text = "TTFT: $ttftStr\n$speed t/s | total: $totalStr\ncontext: ~$estimatedContext/$maxContext"
        }

        if (fullResponse.isNotBlank()) {
            val parsed = parseVoiceStream(fullResponse)
            if (voiceUserMsgIndex != null && voiceUserMsgIndex in messagesList.indices) {
                if (messagesList[voiceUserMsgIndex].text == "Transcribing…") {
                    messagesList[voiceUserMsgIndex] = messagesList[voiceUserMsgIndex].copy(text = "")
                    chatAdapter.notifyItemChanged(voiceUserMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                }
                if (parsed.matchedFormat && parsed.answer.isNullOrBlank()) {
                    val afterHeader = transcriptHeaderRegex.replaceFirst(fullResponse.trimStart(), "")
                    val parts = afterHeader.split(Regex("\\r?\\n\\r?\\n"), limit = 2)
                    if (parts.size == 2) {
                        val t = parts[0].trim().removeSurrounding("**").removeSurrounding("\"").trim()
                        if (t.isNotEmpty()) {
                            messagesList[voiceUserMsgIndex] = messagesList[voiceUserMsgIndex].copy(text = t)
                            chatAdapter.notifyItemChanged(voiceUserMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                        }
                        messagesList[assistantMsgIndex] = ChatMessage(parts[1].trim(), false)
                        chatAdapter.notifyItemChanged(assistantMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                    } else {
                        messagesList[assistantMsgIndex] = ChatMessage(afterHeader.trim(), false)
                        chatAdapter.notifyItemChanged(assistantMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
                    }
                }
            } else if (parsed.waitingForHeader || (parsed.matchedFormat && parsed.answer.isNullOrBlank())) {
                val cleanFallback = transcriptHeaderRegex.replaceFirst(fullResponse.trimStart(), "").trim()
                messagesList[assistantMsgIndex] = ChatMessage(cleanFallback.ifEmpty { fullResponse }, false)
                chatAdapter.notifyItemChanged(assistantMsgIndex, ChatAdapter.PAYLOAD_TEXT_UPDATE)
            }
        }
        
        if (fullResponse.isEmpty() && isGenerating) {
            messagesList[assistantMsgIndex] = ChatMessage("No response from model.", false)
            chatAdapter.notifyItemChanged(assistantMsgIndex)
        }
    }

    private fun refreshSessionAndRetry(
        text: String,
        imagePath: String?,
        audioPath: String?,
        assistantMsgIndex: Int,
        voiceUserMsgIndex: Int? = null
    ) {
        val model = selectedModel ?: return
        
        lifecycleScope.launch {
            messagesList[assistantMsgIndex] = ChatMessage("Optimizing conversation memory...", false)
            chatAdapter.notifyItemChanged(assistantMsgIndex)
            
            // 1. Clean up old engine
            liteRTLMManager.cleanup()
            System.gc()
            
            // 2. Trim history (e.g. budget = 50% of maxContext)
            val budget = (model.maxContext * 0.5).toInt()
            val trimmedHistory = getTrimmedConversationHistory(budget)
            
            // 3. Re-initialize
            val modelPath = withContext(Dispatchers.IO) {
                modelResolver.resolveModelPath(model)
            }
            
            val result = liteRTLMManager.initialize(
                modelPath = modelPath,
                systemPrompt = model.systemPrompt,
                preferredBackend = model.preferredBackend,
                supportsImage = model.supportsImage,
                supportsAudio = model.supportsAudio,
                maxContext = model.maxContext,
                initialMessages = trimmedHistory.takeIf { it.isNotEmpty() }
            )
            
            if (result.isSuccess) {
                // 4. Retry sending the message
                val startTime = System.currentTimeMillis()
                val requestStartTime = startTime
                
                val flow = if (imagePath != null || audioPath != null) {
                    liteRTLMManager.sendMultimodalMessage(text, imagePath = imagePath, audioPath = audioPath)
                } else {
                    liteRTLMManager.sendMessage(text)
                }
                
                collectInferenceFlow(
                    flow = flow,
                    text = text,
                    assistantMsgIndex = assistantMsgIndex,
                    voiceUserMsgIndex = voiceUserMsgIndex,
                    startTime = startTime,
                    requestStartTime = requestStartTime,
                    onFailure = { e ->
                        Log.e(TAG, "Retry inference failed: ${e.message}", e)
                        messagesList[assistantMsgIndex] = ChatMessage("Error after memory optimization: ${e.message}", false)
                        chatAdapter.notifyItemChanged(assistantMsgIndex)
                        isGenerating = false
                        updateSendButtonState()
                    }
                )
                
                isGenerating = false
                updateSendButtonState()
                
            } else {
                val error = result.exceptionOrNull()?.message ?: "Unknown error"
                messagesList[assistantMsgIndex] = ChatMessage("Failed to optimize memory and re-initialize: $error", false)
                chatAdapter.notifyItemChanged(assistantMsgIndex)
                isGenerating = false
                updateSendButtonState()
            }
        }
    }

    private fun copyUriToPendingImagePath(uri: Uri) {
        lifecycleScope.launch {
            try {
                val mimeType = contentResolver.getType(uri)
                val ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(mimeType) ?: "jpg"
                val tempFile = File(cacheDir, "temp_input_image.$ext")
                withContext(Dispatchers.IO) {
                    contentResolver.openInputStream(uri)?.use { input ->
                        tempFile.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                }
                pendingImagePath = tempFile.absolutePath
                Log.i(TAG, "Copied image uri to path: $pendingImagePath")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy image uri", e)
            }
        }
    }

    private fun loadBitmapFromUri(uri: Uri): Bitmap? {
        return try {
            val maxDim = 1024
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val source = ImageDecoder.createSource(contentResolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.isMutableRequired = true
                    var width = info.size.width
                    var height = info.size.height
                    if (width > maxDim || height > maxDim) {
                        val scale = maxDim.toFloat() / Math.max(width, height)
                        width = (width * scale).toInt()
                        height = (height * scale).toInt()
                        decoder.setTargetSize(width, height)
                    }
                }
            } else {
                val bitmap = MediaStore.Images.Media.getBitmap(contentResolver, uri)
                if (bitmap.width > maxDim || bitmap.height > maxDim) {
                    val scale = maxDim.toFloat() / Math.max(bitmap.width, bitmap.height)
                    Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).toInt(), (bitmap.height * scale).toInt(), true)
                } else {
                    bitmap
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Exception loading bitmap", e)
            null
        } catch (e: OutOfMemoryError) {
            Log.e(TAG, "OOM loading bitmap", e)
            null
        }
    }

    private fun clearAttachments() {
        cleanupSpeechRecognizer()
        selectedImageBitmap = null
        pendingImagePath = null
        pendingAudioPath = null
        updateAttachmentPreviews()
        messageEditText.text.clear()
    }

    private fun copyUriToPendingAudioPath(uri: Uri) {
        pendingAttachmentJobs++
        updateSendButtonState()
        lifecycleScope.launch {
            try {
                val mimeType = contentResolver.getType(uri)
                val ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(mimeType) ?: "m4a"
                val displayName = getFileName(uri) ?: "audio.$ext"
                val stagingFile = File(cacheDir, "temp_input_audio_staging.$ext")
                val tempFile = File(cacheDir, "temp_input_audio.$ext")
                withContext(Dispatchers.IO) {
                    contentResolver.openInputStream(uri)?.use { input ->
                        stagingFile.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                    if (tempFile.exists()) tempFile.delete()
                    if (!stagingFile.renameTo(tempFile)) {
                        stagingFile.copyTo(tempFile, overwrite = true)
                        stagingFile.delete()
                    }
                }
                pendingAudioPath = tempFile.absolutePath
                updateAttachmentPreviews()
                if (::audioAttachmentLabel.isInitialized) {
                    audioAttachmentLabel.text = displayName
                }
                Log.i(TAG, "Copied audio uri to path: $pendingAudioPath")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy audio uri", e)
                Toast.makeText(this@MainActivity, "Failed to attach audio file", Toast.LENGTH_SHORT).show()
            } finally {
                pendingAttachmentJobs = (pendingAttachmentJobs - 1).coerceAtLeast(0)
                updateSendButtonState()
            }
        }
    }

    private fun writeBitmapToCacheSync(bitmap: Bitmap, fileName: String): String? {
        return try {
            val stagingFile = File(cacheDir, "${fileName}.tmp")
            val destFile = File(cacheDir, fileName)
            stagingFile.outputStream().use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
            }
            if (destFile.exists()) destFile.delete()
            if (!stagingFile.renameTo(destFile)) {
                stagingFile.copyTo(destFile, overwrite = true)
                stagingFile.delete()
            }
            destFile.absolutePath
        } catch (e: Exception) {
            Log.e(TAG, "Failed to save bitmap to $fileName", e)
            null
        }
    }

    private fun checkCameraPermissionAndStart() {
        hideKeyboard()
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            showCamera()
        } else {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun showCamera() {
        hideKeyboard()
        cameraContainer.visibility = View.VISIBLE
        cameraContainer.requestFocus()
        startCamera()
    }

    private fun hideCamera() {
        cameraContainer.visibility = View.GONE
        try {
            val cameraProviderFuture = androidx.camera.lifecycle.ProcessCameraProvider.getInstance(this)
            val cameraProvider = cameraProviderFuture.get()
            cameraProvider.unbindAll()
        } catch (e: Exception) {
            Log.e(TAG, "Error unbinding camera use cases", e)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = androidx.camera.lifecycle.ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = androidx.camera.core.Preview.Builder().build().also {
                it.setSurfaceProvider(viewFinder.surfaceProvider)
            }

            imageCapture = androidx.camera.core.ImageCapture.Builder()
                .setCaptureMode(androidx.camera.core.ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()

            val cameraSelector = androidx.camera.core.CameraSelector.Builder()
                .requireLensFacing(lensFacing)
                .build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this,
                    cameraSelector,
                    preview,
                    imageCapture
                )
            } catch (exc: Exception) {
                Log.e(TAG, "Use case binding failed", exc)
                Toast.makeText(this, "Failed to start camera", Toast.LENGTH_SHORT).show()
            }
        }, androidx.core.content.ContextCompat.getMainExecutor(this))
    }

    private fun takePhoto() {
        val imageCapture = imageCapture ?: return
        if (isCapturingPhoto) return
        isCapturingPhoto = true
        btnCaptureCamera.isEnabled = false

        val rawPhotoFile = File(cacheDir, "camera_image_raw.jpg")
        val outputOptions = androidx.camera.core.ImageCapture.OutputFileOptions.Builder(rawPhotoFile).build()

        imageCapture.takePicture(
            outputOptions,
            cameraExecutor,
            object : androidx.camera.core.ImageCapture.OnImageSavedCallback {
                override fun onError(exc: androidx.camera.core.ImageCaptureException) {
                    Log.e(TAG, "Photo capture failed: ${exc.message}", exc)
                    isCapturingPhoto = false
                    runOnUiThread {
                        btnCaptureCamera.isEnabled = true
                        Toast.makeText(this@MainActivity, "Photo capture failed", Toast.LENGTH_SHORT).show()
                    }
                }

                override fun onImageSaved(output: androidx.camera.core.ImageCapture.OutputFileResults) {
                    val savedUri = Uri.fromFile(rawPhotoFile)
                    Log.i(TAG, "Photo capture succeeded: $savedUri")
                    runOnUiThread {
                        isCapturingPhoto = false
                        btnCaptureCamera.isEnabled = true
                        hideCamera()
                        pendingAttachmentJobs++
                        updateSendButtonState()
                        lifecycleScope.launch(Dispatchers.IO) {
                            try {
                                val bitmap = loadBitmapFromUri(savedUri)
                                rawPhotoFile.delete()
                                if (bitmap != null) {
                                    val finalPath = writeBitmapToCacheSync(bitmap, "camera_image.jpg")
                                    withContext(Dispatchers.Main) {
                                        selectedImageBitmap = bitmap
                                        pendingImagePath = finalPath
                                        updateAttachmentPreviews()
                                    }
                                } else {
                                    withContext(Dispatchers.Main) {
                                        Toast.makeText(this@MainActivity, "Failed to process captured photo", Toast.LENGTH_SHORT).show()
                                    }
                                }
                            } finally {
                                withContext(Dispatchers.Main) {
                                    pendingAttachmentJobs = (pendingAttachmentJobs - 1).coerceAtLeast(0)
                                    updateSendButtonState()
                                }
                            }
                        }
                    }
                }
            }
        )
    }

    private fun addSystemMessage(text: String) {
        messagesList.add(ChatMessage("$text", false))
        chatAdapter.notifyItemInserted(messagesList.size - 1)
        updateEmptyStateVisibility()
        recyclerView.scrollToPosition(messagesList.size - 1)
    }

    private fun copyToUniqueSentFile(originalPath: String?, prefix: String): String? {
        if (originalPath == null) return null
        return try {
            val srcFile = File(originalPath)
            if (srcFile.exists()) {
                val destFile = File(cacheDir, "${prefix}_${System.currentTimeMillis()}_${srcFile.name}")
                srcFile.copyTo(destFile, overwrite = true)
                destFile.absolutePath
            } else {
                null
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to copy sent file: $originalPath", e)
            null
        }
    }

    internal data class ConversationTurn(
        val isUser: Boolean,
        val imagePath: String? = null,
        val audioPath: String? = null,
        val text: String? = null
    )

    internal fun buildConversationHistoryTurns(): List<ConversationTurn> {
        val turns = mutableListOf<ConversationTurn>()
        for (i in messagesList.indices) {
            val msg = messagesList[i]
            if (msg.isUser) {
                val imagePath = msg.imagePath?.takeIf { File(it).exists() }
                val audioPath = msg.audioPath?.takeIf { File(it).exists() }
                val text = msg.text.takeIf { it.isNotBlank() }
                if (imagePath != null || audioPath != null || text != null) {
                    turns.add(
                        ConversationTurn(
                            isUser = true,
                            imagePath = imagePath,
                            audioPath = audioPath,
                            text = text
                        )
                    )
                }
            } else if (
                i > 0 &&
                messagesList[i - 1].isUser &&
                msg.text.isNotEmpty() &&
                !msg.text.startsWith("Error:") &&
                !msg.text.startsWith("No response")
            ) {
                turns.add(ConversationTurn(isUser = false, text = msg.text))
            }
        }
        return turns
    }

    private fun getConversationHistoryMessages(): List<com.google.ai.edge.litertlm.Message> {
        return buildConversationHistoryTurns().map { turn ->
            if (turn.isUser) {
                val parts = mutableListOf<Content>()
                turn.imagePath?.let { parts.add(Content.ImageFile(it)) }
                turn.audioPath?.let { parts.add(Content.AudioFile(it)) }
                turn.text?.let { parts.add(Content.Text(it)) }
                com.google.ai.edge.litertlm.Message.user(Contents.of(*parts.toTypedArray()))
            } else {
                com.google.ai.edge.litertlm.Message.model(turn.text.orEmpty())
            }
        }
    }

    private fun hideKeyboard() {
        val targetView = this.currentFocus ?: if (::messageEditText.isInitialized) messageEditText else window.decorView
        if (::messageEditText.isInitialized) {
            messageEditText.clearFocus()
        }
        this.currentFocus?.clearFocus()
        WindowCompat.getInsetsController(window, window.decorView).hide(WindowInsetsCompat.Type.ime())
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        imm.hideSoftInputFromWindow(targetView.windowToken, 0)
    }

    private fun showUploadModelDialog(uri: Uri) {
        val filename = getFileName(uri) ?: "custom_model.litertlm"
        val cleanName = filename.removeSuffix(".litertlm").removeSuffix(".tflite")

        val sheet = com.google.android.material.bottomsheet.BottomSheetDialog(this)
        val dialogView = layoutInflater.inflate(R.layout.dialog_upload_model, null)
        sheet.setContentView(dialogView)
        (dialogView.parent as? View)?.setBackgroundColor(android.graphics.Color.TRANSPARENT)
        sheet.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
        sheet.behavior.skipCollapsed = true

        val tvFileName = dialogView.findViewById<TextView>(R.id.dialogModelFileName)
        val etDisplayName = dialogView.findViewById<EditText>(R.id.dialogModelDisplayName)
        val btnNpu = dialogView.findViewById<TextView>(R.id.btnBackendNpu)
        val btnGpu = dialogView.findViewById<TextView>(R.id.btnBackendGpu)
        val btnCpu = dialogView.findViewById<TextView>(R.id.btnBackendCpu)
        val swImage = dialogView.findViewById<com.google.android.material.switchmaterial.SwitchMaterial>(R.id.dialogSupportsImage)
        val swAudio = dialogView.findViewById<com.google.android.material.switchmaterial.SwitchMaterial>(R.id.dialogSupportsAudio)
        val btnToggleAdvanced = dialogView.findViewById<TextView>(R.id.btnToggleAdvanced)
        val advancedContainer = dialogView.findViewById<View>(R.id.advancedSettingsContainer)
        val etSystemPrompt = dialogView.findViewById<EditText>(R.id.dialogSystemPrompt)
        val etMaxContext = dialogView.findViewById<EditText>(R.id.dialogMaxContext)
        val btnCancel = dialogView.findViewById<View>(R.id.btnCancelImport)
        val btnConfirm = dialogView.findViewById<View>(R.id.btnConfirmImport)

        tvFileName.text = filename
        etDisplayName.setText(cleanName)
        etSystemPrompt.setText("You are a helpful assistant.")
        etMaxContext.setText("2048")
        swImage.isChecked = true
        swAudio.isChecked = true

        var selectedBackend = "NPU"
        fun updateBackendSegments() {
            val pairs = listOf(btnNpu to "NPU", btnGpu to "GPU", btnCpu to "CPU")
            for ((btn, key) in pairs) {
                if (key == selectedBackend) {
                    btn.setBackgroundResource(R.drawable.bg_primary_button)
                    btn.setTextColor(0xFF062E6F.toInt())
                } else {
                    btn.background = null
                    btn.setTextColor(0xFF9AA0A6.toInt())
                }
            }
        }
        updateBackendSegments()
        btnNpu.setOnClickListener { selectedBackend = "NPU"; updateBackendSegments() }
        btnGpu.setOnClickListener { selectedBackend = "GPU"; updateBackendSegments() }
        btnCpu.setOnClickListener { selectedBackend = "CPU"; updateBackendSegments() }

        btnToggleAdvanced.setOnClickListener {
            val showing = advancedContainer.visibility == View.VISIBLE
            advancedContainer.visibility = if (showing) View.GONE else View.VISIBLE
            btnToggleAdvanced.text = if (showing) "Advanced settings ▾" else "Advanced settings ▴"
        }

        btnCancel.setOnClickListener { sheet.dismiss() }

        btnConfirm.setOnClickListener {
            val displayName = etDisplayName.text.toString().trim().ifEmpty { cleanName }
            val systemPrompt = etSystemPrompt.text.toString().trim().ifEmpty { "You are a helpful assistant." }
            val maxContext = etMaxContext.text.toString().toIntOrNull()?.coerceAtLeast(256) ?: 2048

            val modelConfig = ModelConfig(
                id = "custom-${System.currentTimeMillis()}",
                name = displayName,
                filename = filename,
                isAsset = false,
                systemPrompt = systemPrompt,
                preferredBackend = selectedBackend,
                supportsImage = swImage.isChecked,
                supportsAudio = swAudio.isChecked,
                defaultPrompt = "",
                maxContext = maxContext
            )

            sheet.dismiss()
            copyModelAndAdd(uri, modelConfig)
        }

        sheet.show()
    }

    private fun getFileName(uri: Uri): String? {
        var result: String? = null
        if (uri.scheme == "content") {
            val cursor: Cursor? = contentResolver.query(uri, null, null, null, null)
            try {
                if (cursor != null && cursor.moveToFirst()) {
                    val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (index != -1) {
                        result = cursor.getString(index)
                    }
                }
            } finally {
                cursor?.close()
            }
        }
        if (result == null) {
            result = uri.path
            val cut = result?.lastIndexOf('/') ?: -1
            if (cut != -1) {
                result = result?.substring(cut + 1)
            }
        }
        return result
    }

    private fun copyModelAndAdd(uri: Uri, modelConfig: ModelConfig) {
        val progressDialog = com.google.android.material.dialog.MaterialAlertDialogBuilder(this)
            .setTitle("Importing ${modelConfig.name}")
            .setMessage("Copying model file into app storage…")
            .setCancelable(false)
            .show()

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val externalDir = getExternalFilesDir(null) ?: File("/sdcard/Android/data/${packageName}/files")
                if (!externalDir.exists()) {
                    externalDir.mkdirs()
                }
                val destFile = File(externalDir, modelConfig.filename)
                
                contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(destFile).use { output ->
                        input.copyTo(output)
                    }
                }
                
                withContext(Dispatchers.Main) {
                    progressDialog.dismiss()
                    ModelResolver.saveCustomModel(this@MainActivity, modelConfig)
                    switchModel(modelConfig)
                    updateModelSelectorLabel()
                    Toast.makeText(this@MainActivity, "${modelConfig.name} imported", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy model file", e)
                withContext(Dispatchers.Main) {
                    progressDialog.dismiss()
                    Toast.makeText(this@MainActivity, "Failed to copy model", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        pendingImagePath?.let { outState.putString("pendingImagePath", it) }
        pendingAudioPath?.let { outState.putString("pendingAudioPath", it) }
        
        val texts = messagesList.map { it.text }.toTypedArray()
        val isUsers = messagesList.map { it.isUser }.toBooleanArray()
        val audioPaths = messagesList.map { it.audioPath ?: "" }.toTypedArray()
        val imagePaths = messagesList.map { it.imagePath ?: "" }.toTypedArray()
        outState.putStringArray("chatTexts", texts)
        outState.putBooleanArray("chatIsUsers", isUsers)
        outState.putStringArray("chatAudioPaths", audioPaths)
        outState.putStringArray("chatImagePaths", imagePaths)
        selectedModel?.let { outState.putString("selectedModelId", it.id) }
    }

    private fun getConversationHistoryTokens(): Int {
        var totalTokens = (selectedModel?.systemPrompt?.length ?: 0) / 4 + 1
        val limit = messagesList.size - 1
        for (i in activeHistoryStartIndex until limit) {
            if (i in messagesList.indices) {
                totalTokens += estimateMessageTokens(messagesList[i])
            }
        }
        return totalTokens
    }

    override fun onStop() {
        super.onStop()
        if (isRecording) {
            isRecording = false
            isFinalizingRecording = true
        }
        cleanupSpeechRecognizer()
        if (::chatAdapter.isInitialized) {
            chatAdapter.releaseMediaPlayer()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        isRecording = false
        cleanupSpeechRecognizer()
        if (::chatAdapter.isInitialized) {
            chatAdapter.releaseMediaPlayer()
        }
        liteRTLMManager.cleanup()
        if (::cameraExecutor.isInitialized) {
            cameraExecutor.shutdown()
        }
    }
}