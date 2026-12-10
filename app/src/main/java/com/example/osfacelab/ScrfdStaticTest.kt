package com.example.osfacelab

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

object ScrfdStaticTest {
    private const val TAG = "SCRFD_TEST"
    private const val SIZE = 640

    fun run(context: Context) {
        val original = context.assets.open("test_face.jpg").use {
            requireNotNull(BitmapFactory.decodeStream(it)) { "无法读取 test_face.jpg" }
        }
        val scale = SIZE.toFloat() / maxOf(original.width, original.height)
        val width = (original.width * scale).toInt().coerceIn(1, SIZE)
        val height = (original.height * scale).toInt().coerceIn(1, SIZE)
        val resized = Bitmap.createScaledBitmap(original, width, height, true)
        val pixels = IntArray(width * height)
        resized.getPixels(pixels, 0, width, 0, 0, width, height)

        val planeSize = SIZE * SIZE
        val input = FloatArray(3 * planeSize) { -127.5f / 128f }
        for (y in 0 until height) {
            for (x in 0 until width) {
                val pixel = pixels[y * width + x]
                val index = y * SIZE + x
                input[index] = (((pixel shr 16) and 255) - 127.5f) / 128f
                input[planeSize + index] = (((pixel shr 8) and 255) - 127.5f) / 128f
                input[2 * planeSize + index] = ((pixel and 255) - 127.5f) / 128f
            }
        }

        val model = context.assets.open("det_500m.onnx").use { it.readBytes() }
        val environment = OrtEnvironment.getEnvironment()
        OrtSession.SessionOptions().use { options ->
            environment.createSession(model, options).use { session ->
                OnnxTensor.createTensor(
                    environment, FloatBuffer.wrap(input), longArrayOf(1, 3, 640, 640)
                ).use { tensor ->
                    val start = System.nanoTime()
                    session.run(mapOf("input.1" to tensor)).use { result ->
                        val elapsedMs = (System.nanoTime() - start) / 1_000_000.0
                        logBestDetection(result, height.toFloat() / original.height)
                        Log.i(TAG, "ONNX 推理耗时：$elapsedMs ms")
                    }
                }
            }
        }
    }

    private fun logBestDetection(result: OrtSession.Result, scale: Float) {
        val strides = intArrayOf(8, 16, 32)
        val scoreNames = arrayOf("443", "468", "493")
        val boxNames = arrayOf("446", "471", "496")
        val pointNames = arrayOf("449", "474", "499")

        fun output(name: String): FloatBuffer {
            return (result.get(name).get() as OnnxTensor).floatBuffer
        }

        var bestScore = 0.5f
        var bestLevel = -1
        var bestIndex = -1
        for (level in strides.indices) {
            val scores = output(scoreNames[level])
            for (index in 0 until scores.limit()) {
                val score = scores.get(index)
                if (score >= 0.5f && (bestLevel == -1 || score > bestScore)) {
                    bestScore = score
                    bestLevel = level
                    bestIndex = index
                }
            }
        }

        if (bestLevel == -1) {
            Log.i(TAG, "未检测到置信度 >= 0.5 的人脸")
            return
        }

        val stride = strides[bestLevel]
        val gridWidth = SIZE / stride
        val cell = bestIndex / 2
        val centerX = (cell % gridWidth) * stride
        val centerY = (cell / gridWidth) * stride
        val boxes = output(boxNames[bestLevel])
        val offset = bestIndex * 4
        val box = listOf(
            (centerX - boxes.get(offset) * stride) / scale,
            (centerY - boxes.get(offset + 1) * stride) / scale,
            (centerX + boxes.get(offset + 2) * stride) / scale,
            (centerY + boxes.get(offset + 3) * stride) / scale
        )

        val points = output(pointNames[bestLevel])
        val landmarks = List(5) { index ->
            val pointOffset = bestIndex * 10 + index * 2
            val x = (centerX + points.get(pointOffset) * stride) / scale
            val y = (centerY + points.get(pointOffset + 1) * stride) / scale
            x to y
        }
        Log.i(TAG, "置信度=$bestScore，框=$box")
        Log.i(TAG, "五点=$landmarks")
    }
}