package com.example.osfacelab

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

internal data class ScrfdFace(
    val box: RectF,
    val points: FloatArray,
    val score: Float
)

internal data class ScrfdResult(
    val faces: List<ScrfdFace>,
    val inferenceMs: Double
)

internal class ScrfdDetector(context: Context) : AutoCloseable {
    private val environment = OrtEnvironment.getEnvironment()
    private val session = OrtSession.SessionOptions().use { options ->
        val scrfdThreads = 1
        options.setIntraOpNumThreads(scrfdThreads)
        android.util.Log.i("SCRFD_CONFIG", "pid=${android.os.Process.myPid()} intraOpThreads=$scrfdThreads")
        val model = context.assets.open("det_500m.onnx").use { it.readBytes() }
        environment.createSession(model, options)
    }

    private val strides = intArrayOf(8, 16, 32)
    private val scoreNames = arrayOf("443", "468", "493")
    private val boxNames = arrayOf("446", "471", "496")
    private val pointNames = arrayOf("449", "474", "499")
    private val input = FloatArray(3 * SIZE * SIZE)
    private val pixels = IntArray(SIZE * SIZE)

    fun detect(bitmap: Bitmap): ScrfdResult {
        val scale = SIZE.toFloat() / maxOf(bitmap.width, bitmap.height)
        val width = (bitmap.width * scale).toInt().coerceIn(1, SIZE)
        val height = (bitmap.height * scale).toInt().coerceIn(1, SIZE)
        val resized = Bitmap.createScaledBitmap(bitmap, width, height, true)

        try {
            resized.getPixels(pixels, 0, width, 0, 0, width, height)
        } finally {
            if (resized !== bitmap) resized.recycle()
        }

        val planeSize = SIZE * SIZE
        input.fill(-127.5f / 128f)

        for (y in 0 until height) {
            for (x in 0 until width) {
                val pixel = pixels[y * width + x]
                val index = y * SIZE + x
                input[index] = (((pixel shr 16) and 255) - 127.5f) / 128f
                input[planeSize + index] = (((pixel shr 8) and 255) - 127.5f) / 128f
                input[2 * planeSize + index] = ((pixel and 255) - 127.5f) / 128f
            }
        }

        val resizeScale = height.toFloat() / bitmap.height
        OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())
        ).use { tensor ->
            val start = System.nanoTime()
            session.run(mapOf("input.1" to tensor)).use { outputs ->
                val elapsedMs = (System.nanoTime() - start) / 1_000_000.0
                return ScrfdResult(decode(outputs, resizeScale), elapsedMs)
            }
        }
    }

    private fun decode(outputs: OrtSession.Result, scale: Float): List<ScrfdFace> {
        fun output(name: String): FloatBuffer {
            return (outputs.get(name).get() as OnnxTensor).floatBuffer
        }

        val candidates = mutableListOf<ScrfdFace>()

        for (level in strides.indices) {
            val stride = strides[level]
            val gridWidth = SIZE / stride
            val scores = output(scoreNames[level])
            val boxes = output(boxNames[level])
            val landmarks = output(pointNames[level])

            for (index in 0 until scores.limit()) {
                val score = scores.get(index)
                if (score < 0.5f) continue

                val cell = index / 2
                val centerX = (cell % gridWidth) * stride
                val centerY = (cell / gridWidth) * stride
                val offset = index * 4
                val box = RectF(
                    (centerX - boxes.get(offset) * stride) / scale,
                    (centerY - boxes.get(offset + 1) * stride) / scale,
                    (centerX + boxes.get(offset + 2) * stride) / scale,
                    (centerY + boxes.get(offset + 3) * stride) / scale
                )

                val points = FloatArray(10)
                for (point in 0 until 5) {
                    val xIndex = point * 2
                    val offset = index * 10 + xIndex
                    points[xIndex] = (centerX + landmarks.get(offset) * stride) / scale
                    points[xIndex + 1] =
                        (centerY + landmarks.get(offset + 1) * stride) / scale
                }

                candidates.add(ScrfdFace(box, points, score))
            }
        }

        val selected = mutableListOf<ScrfdFace>()
        for (candidate in candidates.sortedByDescending { it.score }) {
            if (selected.none { overlap(it.box, candidate.box) > 0.4f }) {
                selected.add(candidate)
            }
        }
        return selected
    }

    private fun overlap(a: RectF, b: RectF): Float {
        val width = (minOf(a.right, b.right) - maxOf(a.left, b.left)).coerceAtLeast(0f)
        val height = (minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)).coerceAtLeast(0f)
        val intersection = width * height
        val union = a.width() * a.height() + b.width() * b.height() - intersection
        return if (union > 0f) intersection / union else 0f
    }

    override fun close() {
        session.close()
    }

    private companion object {
        const val SIZE = 640
    }
}