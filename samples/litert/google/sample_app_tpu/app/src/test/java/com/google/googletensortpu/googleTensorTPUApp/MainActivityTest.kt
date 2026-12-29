package com.google.googletensortpu.googleTensorTPUApp

import android.content.Context
import android.os.Bundle
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowDialog
import org.robolectric.shadows.ShadowLooper
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [30])
class MainActivityTest {

    private lateinit var context: Context

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        
        // Reset AVAILABLE_MODELS to initial empty state (no bundled models)
        ModelResolver.AVAILABLE_MODELS.clear()
        
        val prefs = context.getSharedPreferences("ModelResolverPrefs", Context.MODE_PRIVATE)
        prefs.edit().clear().commit()
    }

    @Test
    fun testGetConversationHistoryMessages() {
        val controller = Robolectric.buildActivity(MainActivity::class.java).setup()
        val activity = controller.get()
        
        // Let's populate messagesList using reflection
        val messagesListField = MainActivity::class.java.getDeclaredField("messagesList")
        messagesListField.isAccessible = true
        @Suppress("UNCHECKED_CAST")
        val messagesList = messagesListField.get(activity) as MutableList<ChatMessage>
        
        // System message (should be ignored)
        messagesList.add(ChatMessage("Welcome system message", false))
        
        // User turn 1
        messagesList.add(ChatMessage("Hello model", true))
        
        // Model turn 1
        messagesList.add(ChatMessage("Hello user!", false))
        
        // User turn 2 (multimodal - fake files)
        val imageFile = File(activity.cacheDir, "fake_image.jpg")
        imageFile.createNewFile()
        val audioFile = File(activity.cacheDir, "fake_audio.wav")
        audioFile.createNewFile()
        
        messagesList.add(
            ChatMessage(
                text = "See this and hear this",
                isUser = true,
                imagePath = imageFile.absolutePath,
                audioPath = audioFile.absolutePath
            )
        )
        
        // Model turn 2
        messagesList.add(ChatMessage("I see and hear it.", false))
        
        // Model turn 3 (system message or error should be ignored)
        messagesList.add(ChatMessage("Error: something failed", false))
        
        // Invoke buildConversationHistoryTurns directly so this JVM unit test runs on JDK 17/21
        // without loading litertlm-android's Java 25 (class file version 69) bytecode in Robolectric.
        val history = activity.buildConversationHistoryTurns()

        // Check size: should be 4 (User 1, Model 1, User 2, Model 2)
        assertEquals(4, history.size)

        // Turn 1
        assertTrue(history[0].isUser)
        assertEquals("Hello model", history[0].text)
        assertNull(history[0].imagePath)
        assertNull(history[0].audioPath)

        // Turn 2
        assertFalse(history[1].isUser)
        assertEquals("Hello user!", history[1].text)

        // Turn 3
        assertTrue(history[2].isUser)
        assertEquals(imageFile.absolutePath, history[2].imagePath)
        assertEquals(audioFile.absolutePath, history[2].audioPath)
        assertEquals("See this and hear this", history[2].text)

        // Turn 4
        assertFalse(history[3].isUser)
        assertEquals("I see and hear it.", history[3].text)
    }

    @Test
    fun testActivityRecreationRestoresCustomModel() {
        // 1. Save two custom models so restoration proves the non-first selection is kept
        val firstModel = ModelConfig(
            id = "first-custom-model",
            name = "First Custom Model",
            filename = "first_custom.litertlm",
            isAsset = false
        )
        val customModel = ModelConfig(
            id = "my-custom-model",
            name = "My Custom Model",
            filename = "my_custom.litertlm",
            isAsset = false
        )
        ModelResolver.saveCustomModel(context, firstModel)
        ModelResolver.saveCustomModel(context, customModel)

        // 2. Launch the activity using Robolectric
        val controller = Robolectric.buildActivity(MainActivity::class.java)
        controller.create()
        controller.start()
        controller.resume()

        val activity = controller.get()
        ShadowLooper.idleMainLooper()

        // First imported model is auto-selected initially
        val textSelectedModel: TextView = activity.findViewById(R.id.textSelectedModel)
        assertEquals("First Custom Model", textSelectedModel.text.toString())

        // Open the model picker bottom sheet and choose the second custom model
        activity.findViewById<View>(R.id.modelSelectorButton).performClick()
        ShadowLooper.idleMainLooper()
        val sheet = ShadowDialog.getLatestDialog()
        assertNotNull("Model picker sheet should open", sheet)
        val container: LinearLayout = sheet.findViewById(R.id.sheetModelsContainer)
        assertEquals(2, container.childCount)
        container.getChildAt(1).performClick()
        ShadowLooper.idleMainLooper()
        assertEquals("My Custom Model", textSelectedModel.text.toString())

        val initialSelectedModelField = MainActivity::class.java.getDeclaredField("selectedModel")
        initialSelectedModelField.isAccessible = true
        val initialSelectedModel = initialSelectedModelField.get(activity) as? ModelConfig
        assertNotNull("selectedModel should be set on initial activity before saving state", initialSelectedModel)
        assertEquals("my-custom-model", initialSelectedModel?.id)

        // Save instance state
        val savedInstanceState = Bundle()
        controller.saveInstanceState(savedInstanceState)

        // Destroy the activity
        controller.pause()
        controller.stop()
        controller.destroy()

        // Simulate process death / classloader reload by resetting static state
        ModelResolver.AVAILABLE_MODELS.clear()

        // 3. Recreate the activity with the saved instance state
        val recreatedController = Robolectric.buildActivity(MainActivity::class.java)
        recreatedController.create(savedInstanceState)
        recreatedController.start()
        recreatedController.restoreInstanceState(savedInstanceState)
        recreatedController.resume()
        recreatedController.visible()
        
        val recreatedActivity = recreatedController.get()
        
        // 4. Verify that selectedModel is restored and not null using reflection
        val selectedModelField = MainActivity::class.java.getDeclaredField("selectedModel")
        selectedModelField.isAccessible = true
        val restoredModel = selectedModelField.get(recreatedActivity) as? ModelConfig
        
        assertNotNull("selectedModel should not be null after recreation", restoredModel)
        assertEquals("my-custom-model", restoredModel?.id)
    }

}
