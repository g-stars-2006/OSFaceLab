package com.example.osfacelab

import android.content.Context
import android.graphics.BitmapFactory
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.sqrt

object EdgeFaceStaticTest {
    private const val TAG = "EDGEFACE_TEST"
    private const val SIZE = 112

    fun run(context: Context) {
        val environment = OrtEnvironment.getEnvironment()
        val model = context.assets.open("edgeface_xxs.onnx").use { it.readBytes() }

        OrtSession.SessionOptions().use { options ->
            environment.createSession(model, options).use { session ->
                val reference = embed(context, environment, session, "test_face")
                val same = embed(context, environment, session, "same_face")
                val other = embed(context, environment, session, "other_face")

                Log.i(TAG, "特征向量维度：${reference.size}")
                Log.i(TAG, "同人相似度：${cosine(reference, same)}")
                Log.i(TAG, "异人相似度：${cosine(reference, other)}")
            }
        }
    }

    private fun embed(
        context: Context,
        environment: OrtEnvironment,
        session: OrtSession,
        name: String
    ): FloatArray {
        val bitmap = context.assets.open("edgeface_test/$name.png").use {
            requireNotNull(BitmapFactory.decodeStream(it))
        }
        val plane = SIZE * SIZE
        val pixels = IntArray(plane)

        try {
            require(bitmap.width == SIZE && bitmap.height == SIZE) {
                "$name.png 必须是 112 × 112"
            }
            bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        } finally {
            bitmap.recycle()
        }

        val input = FloatArray(3 * plane)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            input[i] = ((pixel shr 16) and 255) / 127.5f - 1f
            input[plane + i] = ((pixel shr 8) and 255) / 127.5f - 1f
            input[2 * plane + i] = (pixel and 255) / 127.5f - 1f
        }

        val shape = longArrayOf(1L, 3L, 112L, 112L)
        OnnxTensor.createTensor(environment, FloatBuffer.wrap(input), shape).use { tensor ->
            session.run(mapOf("face" to tensor)).use { output ->
                val buffer = (output.get("embedding").get() as OnnxTensor).floatBuffer
                require(buffer.remaining() == 512) { "EdgeFace 输出维度应为 512" }
                return FloatArray(512).also { buffer.get(it) }
            }
        }
    }

    private fun cosine(a: FloatArray, b: FloatArray): Double {
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        for (i in a.indices) {
            val x = a[i].toDouble()
            val y = b[i].toDouble()
            dot += x * y
            normA += x * x
            normB += y * y
        }
        require(normA > 0.0 && normB > 0.0) { "特征向量无效" }
        return dot / sqrt(normA * normB)
    }
}

