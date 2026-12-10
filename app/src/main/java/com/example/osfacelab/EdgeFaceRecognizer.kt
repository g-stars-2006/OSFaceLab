package com.example.osfacelab

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.util.AtomicFile
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileNotFoundException
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.Locale
import kotlin.math.sqrt

internal class EdgeFaceRecognizer(context: Context) : AutoCloseable {
    private val appContext = context.applicationContext
    private val templateFile = AtomicFile(
        File(appContext.noBackupFilesDir, "edgeface_template.bin")
    )
    private var template: FloatArray? = readTemplate()
    private val environment = OrtEnvironment.getEnvironment()
    private val modelSession = lazy {
        val model = appContext.assets.open("edgeface_xxs.onnx").use { it.readBytes() }
        OrtSession.SessionOptions().use { options ->
            environment.createSession(model, options)
        }
    }

    fun analyze(bitmap: Bitmap, detections: List<ScrfdFace>, register: Boolean): String {
        if (detections.size != 1) {
            return when {
                register -> "注册未完成，请让画面中只有一张脸，再点注册"
                detections.isEmpty() -> "未检测到人脸"
                else -> "请仅保留一人入镜"
            }
        }


        val registered = template

        android.util.Log.i(
            "EDGEFACE_TEMPLATE",
            "pid=${android.os.Process.myPid()}, hasTemplate=${registered != null}, register=$register"
        )

        if (register && registered != null) return "已注册，请先删除旧模板"
        if (!register && registered == null) return "尚未注册，请点击注册本人"
        if (register && registered != null) return "已注册，请先删除旧模板"
        if (!register && registered == null) return "尚未注册，请点击注册本人"

        val aligned = align(bitmap, detections.single().points)
        val feature = try {
            embed(aligned)
        } finally {
            aligned.recycle()
        }

        if (register) {
            writeTemplate(feature)
            template = feature
            return "注册成功"
        }

        val reference = checkNotNull(registered)
        var score = 0.0
        for (i in feature.indices) {
            score += reference[i].toDouble() * feature[i]
        }

        val identity = if (score >= MATCH_THRESHOLD) "已注册用户" else "未知人员"
        return "$identity · 相似度 ${String.format(Locale.US, "%.3f", score)}"
    }

    fun deleteTemplate() {
        templateFile.delete()
        check(!templateFile.baseFile.exists()) { "模板删除失败" }
        template = null
    }

    private fun align(source: Bitmap, points: FloatArray): Bitmap {
        require(points.size == 10) { "人脸对齐需要五个关键点" }

        var sourceX = 0.0
        var sourceY = 0.0
        var targetX = 0.0
        var targetY = 0.0
        for (i in 0 until 10 step 2) {
            sourceX += points[i] / 5.0
            sourceY += points[i + 1] / 5.0
            targetX += TARGET_POINTS[i] / 5.0
            targetY += TARGET_POINTS[i + 1] / 5.0
        }

        var spread = 0.0
        var dot = 0.0
        var cross = 0.0
        for (i in 0 until 10 step 2) {
            val x = points[i] - sourceX
            val y = points[i + 1] - sourceY
            val u = TARGET_POINTS[i] - targetX
            val v = TARGET_POINTS[i + 1] - targetY
            spread += x * x + y * y
            dot += x * u + y * v
            cross += x * v - y * u
        }

        require(spread.isFinite() && spread > 1e-6) { "关键点无效" }
        val a = dot / spread
        val b = cross / spread
        val tx = targetX - a * sourceX + b * sourceY
        val ty = targetY - b * sourceX - a * sourceY

        val transform = Matrix().apply {
            setValues(
                floatArrayOf(
                    a.toFloat(), -b.toFloat(), tx.toFloat(),
                    b.toFloat(),  a.toFloat(), ty.toFloat(),
                    0f, 0f, 1f
                )
            )
        }

        return Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888).also { aligned ->
            aligned.eraseColor(Color.BLACK)
            Canvas(aligned).drawBitmap(source, transform, Paint(Paint.FILTER_BITMAP_FLAG))
        }
    }

    private fun embed(bitmap: Bitmap): FloatArray {
        val planeSize = SIZE * SIZE
        val pixels = IntArray(planeSize)
        bitmap.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)

        val input = FloatArray(3 * planeSize)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            input[i] = ((pixel shr 16) and 255) / 127.5f - 1f
            input[planeSize + i] = ((pixel shr 8) and 255) / 127.5f - 1f
            input[2 * planeSize + i] = (pixel and 255) / 127.5f - 1f
        }

        OnnxTensor.createTensor(
            environment,
            FloatBuffer.wrap(input),
            longArrayOf(1, 3, 112, 112)
        ).use { tensor ->
            modelSession.value.run(mapOf("face" to tensor)).use { result ->
                val buffer = (result.get("embedding").get() as OnnxTensor).floatBuffer
                require(buffer.remaining() == DIMENSION) { "EdgeFace 输出应为 512 维" }
                val feature = FloatArray(DIMENSION)
                buffer.get(feature)

                val norm = sqrt(feature.sumOf { it.toDouble() * it })
                require(norm.isFinite() && norm > 0.0) { "EdgeFace 特征无效" }
                return FloatArray(DIMENSION) { (feature[it] / norm).toFloat() }
            }
        }
    }

    private fun readTemplate(): FloatArray? {
        val bytes = try {
            templateFile.readFully()
        } catch (_: FileNotFoundException) {
            return null
        }
        require(bytes.size == DIMENSION * 4) { "本地模板大小不正确" }
        return FloatArray(DIMENSION).also { ByteBuffer.wrap(bytes).asFloatBuffer().get(it) }
    }

    private fun writeTemplate(feature: FloatArray) {
        val bytes = ByteBuffer.allocate(DIMENSION * 4)
        bytes.asFloatBuffer().put(feature)
        val stream = templateFile.startWrite()
        try {
            stream.write(bytes.array())
            templateFile.finishWrite(stream)
        } catch (error: Exception) {
            templateFile.failWrite(stream)
            throw error
        }
    }

    override fun close() {
        if (modelSession.isInitialized()) modelSession.value.close()
    }

    private companion object {
        const val SIZE = 112
        const val DIMENSION = 512
        const val MATCH_THRESHOLD = 0.40

        val TARGET_POINTS = floatArrayOf(
            38.2946f, 51.6963f,
            73.5318f, 51.5014f,
            56.0252f, 71.7366f,
            41.5493f, 92.3655f,
            70.7299f, 92.2041f
        )
    }
}
