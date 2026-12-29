package com.google.googletensortpu.googleTensorTPUApp

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.media.MediaPlayer
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.recyclerview.widget.RecyclerView

class ChatAdapter(private val messages: List<ChatMessage>) :
    RecyclerView.Adapter<RecyclerView.ViewHolder>() {

    companion object {
        private const val TAG = "ChatAdapter"
        private const val VIEW_TYPE_USER = 1
        private const val VIEW_TYPE_BOT = 2
        const val PAYLOAD_TEXT_UPDATE = "payload_text_update"
    }

    private var mediaPlayer: MediaPlayer? = null
    private var playingPath: String? = null

    class UserViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val userBubbleContainer: View? = view.findViewById(R.id.userBubbleContainer)
        val messageText: TextView = view.findViewById(R.id.messageText)
        val messageImage: ImageView = view.findViewById(R.id.messageImage)
        val messageImageCard: View? = view.findViewById(R.id.messageImageCard)
        val audioLayout: View? = view.findViewById(R.id.audioLayout)
        val audioTextDivider: View? = view.findViewById(R.id.audioTextDivider)
        val audioPlayIcon: ImageView? = view.findViewById(R.id.audioPlayIcon)
        val audioLabel: TextView? = view.findViewById(R.id.audioLabel)
    }

    class BotViewHolder(view: View) : RecyclerView.ViewHolder(view) {
        val messageText: TextView = view.findViewById(R.id.messageText)
        val messageImage: ImageView = view.findViewById(R.id.messageImage)
        val messageImageCard: View? = view.findViewById(R.id.messageImageCard)
    }

    override fun getItemViewType(position: Int): Int {
        return if (messages[position].isUser) VIEW_TYPE_USER else VIEW_TYPE_BOT
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RecyclerView.ViewHolder {
        return if (viewType == VIEW_TYPE_USER) {
            val view = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_chat_user, parent, false)
            UserViewHolder(view)
        } else {
            val view = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_chat_bot, parent, false)
            BotViewHolder(view)
        }
    }

    override fun onBindViewHolder(
        holder: RecyclerView.ViewHolder,
        position: Int,
        payloads: MutableList<Any>
    ) {
        if (payloads.contains(PAYLOAD_TEXT_UPDATE)) {
            val message = messages[position]
            if (holder is BotViewHolder) {
                holder.messageText.text = if (message.text.isEmpty()) "Thinking…" else MarkdownFormatter.format(message.text)
                return
            } else if (holder is UserViewHolder) {
                val hasText = message.text.isNotEmpty()
                val hasAudio = message.audioPath != null
                holder.messageText.text = message.text
                holder.messageText.visibility = if (hasText) View.VISIBLE else View.GONE
                holder.audioTextDivider?.visibility = if (hasAudio && hasText) View.VISIBLE else View.GONE
                holder.userBubbleContainer?.visibility = if (hasAudio || hasText) View.VISIBLE else View.GONE
                return
            }
        }
        super.onBindViewHolder(holder, position, payloads)
    }

    override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int) {
        val message = messages[position]
        if (holder is UserViewHolder) {
            val hasText = message.text.isNotEmpty()
            val hasAudio = message.audioPath != null
            holder.messageText.text = message.text
            holder.messageText.visibility = if (hasText) View.VISIBLE else View.GONE
            holder.audioTextDivider?.visibility = if (hasAudio && hasText) View.VISIBLE else View.GONE
            holder.userBubbleContainer?.visibility = if (hasAudio || hasText) View.VISIBLE else View.GONE

            if (message.image != null) {
                holder.messageImage.setImageBitmap(message.image)
                holder.messageImage.visibility = View.VISIBLE
                holder.messageImageCard?.visibility = View.VISIBLE
            } else {
                holder.messageImage.setImageDrawable(null)
                holder.messageImage.visibility = View.GONE
                holder.messageImageCard?.visibility = View.GONE
            }

            if (hasAudio) {
                val audioPath = message.audioPath!!
                holder.audioLayout?.visibility = View.VISIBLE
                val isPlayingThis = playingPath == audioPath && isMediaPlayerPlaying()
                holder.audioPlayIcon?.setImageResource(
                    if (isPlayingThis) R.drawable.ic_pause_circle else R.drawable.ic_play_circle
                )
                holder.audioLabel?.text = if (isPlayingThis) "Playing audio…" else "Voice clip"

                holder.audioLayout?.setOnClickListener {
                    toggleAudio(audioPath)
                }
            } else {
                holder.audioLayout?.visibility = View.GONE
                holder.audioLayout?.setOnClickListener(null)
            }
        } else if (holder is BotViewHolder) {
            holder.messageText.text = if (message.text.isEmpty()) "Thinking…" else MarkdownFormatter.format(message.text)
            if (message.image != null) {
                holder.messageImage.setImageBitmap(message.image)
                holder.messageImage.visibility = View.VISIBLE
                holder.messageImageCard?.visibility = View.VISIBLE
            } else {
                holder.messageImage.setImageDrawable(null)
                holder.messageImage.visibility = View.GONE
                holder.messageImageCard?.visibility = View.GONE
            }

            holder.messageText.setOnLongClickListener { view ->
                if (message.text.isNotBlank()) {
                    val clipboard = view.context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                    clipboard.setPrimaryClip(ClipData.newPlainText("Tensor AI Response", message.text))
                    Toast.makeText(view.context, "Copied to clipboard", Toast.LENGTH_SHORT).show()
                }
                true
            }
        }
    }

    private fun isMediaPlayerPlaying(): Boolean {
        return try {
            mediaPlayer?.isPlaying == true
        } catch (_: IllegalStateException) {
            false
        }
    }

    private fun toggleAudio(path: String) {
        val wasPlayingSame = playingPath == path && isMediaPlayerPlaying()
        releaseMediaPlayer()
        if (wasPlayingSame) {
            return
        }

        try {
            val player = MediaPlayer().apply {
                setDataSource(path)
                prepare()
                setOnCompletionListener {
                    releaseMediaPlayer()
                }
                setOnErrorListener { _, what, extra ->
                    Log.w(TAG, "MediaPlayer error: what=$what extra=$extra")
                    releaseMediaPlayer()
                    true
                }
                start()
            }
            mediaPlayer = player
            playingPath = path
            notifyDataSetChanged()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to play audio: $path", e)
            releaseMediaPlayer()
        }
    }

    fun releaseMediaPlayer() {
        val hadPlaying = playingPath != null || mediaPlayer != null
        try {
            mediaPlayer?.let { player ->
                try {
                    if (player.isPlaying) {
                        player.stop()
                    }
                } catch (_: IllegalStateException) {
                }
                try {
                    player.release()
                } catch (_: Exception) {
                }
            }
        } finally {
            mediaPlayer = null
            playingPath = null
        }
        if (hadPlaying) {
            notifyDataSetChanged()
        }
    }

    override fun getItemCount() = messages.size
}
