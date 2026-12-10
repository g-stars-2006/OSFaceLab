package com.example.osfacelab

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.BitmapFactory
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp

object MiniFasStaticTest {
    private const val TAG = "MINIFAS_TEST"
    private const val SIZE = 80
    private const val PIXELS = SIZE * SIZE

    private enum class InputFormat(val blueFirst: Boolean, val divisor: Float) {
        BGR_0_255(true, 1f),
        BGR_0_1(true, 255f),
        RGB_0_255(false, 1f),
        RGB_0_1(false, 255f)
    }

    fun run(context: Context) {
        val env = OrtEnvironment.getEnvironment()
        val model = context.assets.open("minifasnetv2.onnx").use { it.readBytes() }

        OrtSession.SessionOptions().use { options ->
            env.createSession(model, options).use { session ->
                var confirmedFormat: InputFormat? = null

                for ((name, expectedClass) in listOf("real" to 1, "print" to 2, "screen" to 2)) {
                    val reference = readReference(context, name)
                    val pixels = readPixels(context, name)

                    val errors = InputFormat.entries.associateWith { format ->
                        maxError(toTensor(pixels, format), reference)
                    }
                    Log.i(TAG, "$name: 各格式的张量最大误差=$errors")

                    val matches = errors.filterValues { it <= 1e-6f }.keys
                    check(matches.size == 1) {
                        "$name: 无法唯一确定输入格式，请确认 PNG 和 BIN 来自同一次导出"
                    }
                    val format = matches.single()
                    check(confirmedFormat == null || confirmedFormat == format) {
                        "$name: 三张图的输入格式不一致"
                    }
                    confirmedFormat = format

                    val pngScores = infer(env, session, toTensor(pixels, format))
                    val binScores = infer(env, session, reference)
                    val category = pngScores.indices.maxByOrNull { pngScores[it] }!!
                    val scoreError = pngScores.indices.maxOf {
                        abs(pngScores[it] - binScores[it])
                    }
                    check(category == expectedClass && scoreError <= 1e-5) {
                        "$name: 推理对照失败，类别=$category，分数最大误差=$scoreError"
                    }

                    Log.i(
                        TAG,
                        "$name: PNG 对照通过，格式=$format，类别=$category，" +
                                "真人分数=${pngScores[1]}，分数最大误差=$scoreError"
                    )
                }

                Log.i(TAG, "三张 PNG 全部通过，输入格式=$confirmedFormat")
            }
        }
    }

    private fun readReference(context: Context, name: String): FloatArray {
        val path = "minifas_test/${name}_input.bin"
        val bytes = context.assets.open(path).use { it.readBytes() }
        check(bytes.size == 3 * PIXELS * Float.SIZE_BYTES) {
            "$path 大小异常，实际为 ${bytes.size} 字节"
        }
        val buffer = ByteBuffer.wrap(bytes)
            .order(ByteOrder.LITTLE_ENDIAN)
            .asFloatBuffer()
        return FloatArray(3 * PIXELS).also { buffer.get(it) }
    }

    private fun readPixels(context: Context, name: String): IntArray {
        val path = "minifas_test/${name}_crop.png"
        val bitmap = context.assets.open(path).use { BitmapFactory.decodeStream(it) }
            ?: error("无法解码 $path")

        try {
            check(bitmap.width == SIZE && bitmap.height == SIZE) {
                "$path 应为 80×80，实际为 ${bitmap.width}×${bitmap.height}"
            }
            return IntArray(PIXELS).also {
                bitmap.getPixels(it, 0, SIZE, 0, 0, SIZE, SIZE)
            }
        } finally {
            bitmap.recycle()
        }
    }

    private fun toTensor(pixels: IntArray, format: InputFormat): FloatArray {
        val tensor = FloatArray(3 * PIXELS)
        val redOffset = if (format.blueFirst) 2 * PIXELS else 0
        val blueOffset = if (format.blueFirst) 0 else 2 * PIXELS

        for (i in pixels.indices) {
            val pixel = pixels[i]
            tensor[redOffset + i] = ((pixel ushr 16) and 255) / format.divisor
            tensor[PIXELS + i] = ((pixel ushr 8) and 255) / format.divisor
            tensor[blueOffset + i] = (pixel and 255) / format.divisor
        }
        return tensor
    }

    private fun maxError(a: FloatArray, b: FloatArray): Float =
        a.indices.maxOf { abs(a[it] - b[it]) }

    private fun infer(
        env: OrtEnvironment,
        session: OrtSession,
        input: FloatArray
    ): DoubleArray {
        val shape = longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
            session.run(mapOf("face" to tensor)).use { result ->
                val logits = (result[0].value as Array<*>).single() as FloatArray
                check(logits.size == 3) { "模型应输出 3 个类别" }

                val peak = logits.maxOrNull()!!.toDouble()
                val scores = DoubleArray(3) { exp(logits[it].toDouble() - peak) }
                val sum = scores.sum()
                return DoubleArray(3) { scores[it] / sum }
            }
        }
    }
}