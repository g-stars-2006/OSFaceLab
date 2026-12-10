package com.example.osfacelab

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.os.SystemClock
import java.nio.FloatBuffer
import kotlin.math.exp

class MiniFasDetector(context: Context) : AutoCloseable {

    data class Result(
        val category: Int,
        val liveScore: Double,
        val inferenceMs: Double
    )

    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = OrtSession.SessionOptions().use { options ->
        val model = context.assets.open("minifasnetv2.onnx").use { it.readBytes() }
        env.createSession(model, options)
    }

    private val patch = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(patch)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val destination = Rect(0, 0, SIZE, SIZE)
    private val pixels = IntArray(PIXELS)
    private val input = FloatArray(3 * PIXELS)
    private val shape = longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())

    // 从 CameraX 的同一个分析线程调用，便于复用缓冲区。
    fun detect(frame: Bitmap, faceBox: RectF): Result? {
        val crop = cropRect(frame, faceBox) ?: return null
        canvas.drawBitmap(frame, crop, destination, paint)
        patch.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)

        for (i in pixels.indices) {
            val argb = pixels[i]
            input[i] = (argb and 255).toFloat()
            input[PIXELS + i] = ((argb ushr 8) and 255).toFloat()
            input[2 * PIXELS + i] = ((argb ushr 16) and 255).toFloat()
        }

        return OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
            val start = SystemClock.elapsedRealtimeNanos()
            session.run(mapOf("face" to tensor)).use { output ->
                val elapsedMs = (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000.0

                val logits = (output[0].value as Array<*>).single() as FloatArray
                check(logits.size == 3 && logits.all { it.isFinite() })
                val category = logits.indices.maxByOrNull { logits[it] }!!
                val peak = logits[category].toDouble()
                val weights = DoubleArray(3) { exp(logits[it].toDouble() - peak) }

                Result(category, weights[1] / weights.sum(), elapsedMs)
            }
        }
    }

    private fun cropRect(frame: Bitmap, box: RectF): Rect? {
        val maxX = (frame.width - 1).toFloat()
        val maxY = (frame.height - 1).toFloat()

        val x0 = box.left.coerceIn(0f, maxX)
        val y0 = box.top.coerceIn(0f, maxY)
        val x1 = box.right.coerceIn(0f, maxX)
        val y1 = box.bottom.coerceIn(0f, maxY)
        val width = x1 - x0
        val height = y1 - y0
        if (!width.isFinite() || !height.isFinite() || width <= 0f || height <= 0f) {
            return null
        }

        val scale = minOf(2.7f, maxX / width, maxY / height)
        val cropWidth = width * scale
        val cropHeight = height * scale
        val left = ((x0 + x1 - cropWidth) / 2f)
            .coerceIn(0f, (maxX - cropWidth).coerceAtLeast(0f))
        val top = ((y0 + y1 - cropHeight) / 2f)
            .coerceIn(0f, (maxY - cropHeight).coerceAtLeast(0f))

        return Rect(
            left.toInt(),
            top.toInt(),
            (left + cropWidth).coerceAtMost(maxX).toInt() + 1,
            (top + cropHeight).coerceAtMost(maxY).toInt() + 1
        )
    }

    override fun close() {
        try {
            session.close()
        } finally {
            patch.recycle()
        }
    }

    private companion object {
        const val SIZE = 80
        const val PIXELS = SIZE * SIZE
    }
}

