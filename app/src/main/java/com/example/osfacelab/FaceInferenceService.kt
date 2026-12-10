package com.example.osfacelab

import android.app.Service
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import android.os.Bundle
import android.os.IBinder
import android.os.Process
import android.os.SystemClock
import android.util.Log
import java.util.Locale

class FaceInferenceService : Service() {
    private val detectorLock = Any()
    private var detector: ScrfdDetector? = null
    private var miniFasDetector: MiniFasDetector? = null
    private var recognizer: EdgeFaceRecognizer? = null
    private var consecutiveLiveResults = 0
    private var destroyed = false

    private val binder = object : IFaceInferenceService.Stub() {
        override fun getServicePid(): Int = Process.myPid()

        override fun runScrfdStaticTest(): String {
            return try {
                val bitmap = assets.open("test_face.jpg").use { input ->
                    BitmapFactory.decodeStream(input)
                } ?: error("无法解码 test_face.jpg")

                val result = detectBitmap(bitmap)
                val faces = result.getInt("faceCount")
                val bestScore = if (faces == 0) {
                    "无"
                } else {
                    String.format(Locale.US, "%.4f", result.getFloat("bestScore"))
                }
                val elapsed = String.format(
                    Locale.US,
                    "%.2f",
                    result.getDouble("inferenceMs")
                )

                "status=OK, inferencePid=${Process.myPid()}, faces=$faces, " +
                        "bestScore=$bestScore, inferenceMs=$elapsed"
            } catch (error: Exception) {
                Log.e("FACE_BINDER", "SCRFD 静态推理失败", error)
                "status=ERROR, inferencePid=${Process.myPid()}, error=${error.message}"
            }
        }

        override fun detectFrame(jpeg: ByteArray, register: Boolean): Bundle {
            return try {
                require(jpeg.isNotEmpty() && jpeg.size <= 256 * 1024) {
                    "JPEG 大小异常：${jpeg.size} 字节"
                }

                val bitmap = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
                    ?: error("无法解码收到的 JPEG")

                detectBitmap(bitmap, includeLiveness = true, register = register)
            } catch (error: Exception) {
                synchronized(detectorLock) {
                    consecutiveLiveResults = 0
                }
                Log.e("FACE_BINDER", "远程 SCRFD 帧检测失败", error)
                Bundle().apply {
                    putBoolean("ok", false)
                    putInt("inferencePid", Process.myPid())
                    putString("error", error.message ?: error.javaClass.simpleName)
                }
            }
        }

        override fun deleteTemplate(): String {
            return try {
                synchronized(detectorLock) {
                    check(!destroyed) { "AI 服务已销毁" }

                    val activeRecognizer = recognizer
                        ?: EdgeFaceRecognizer(applicationContext).also {
                            recognizer = it
                        }

                    activeRecognizer.deleteTemplate()

                    consecutiveLiveResults = 0
                    Log.i(
                        "FACE_BINDER",
                        "EDGEFACE_DELETE inferencePid=${Process.myPid()}, status=OK"
                    )
                    "模板已删除"
                }
            } catch (error: Exception) {
                Log.e("FACE_BINDER", "远程删除模板失败", error)
                "删除模板失败，请查看 Logcat"
            }
        }
    }

    private fun detectBitmap(
        bitmap: Bitmap,
        includeLiveness: Boolean = false,
        register: Boolean = false
    ): Bundle {
        try {
            return synchronized(detectorLock) {
                check(!destroyed) { "AI 服务已销毁" }

                val pipelineStartNs = SystemClock.elapsedRealtimeNanos()
                val activeDetector = detector ?: ScrfdDetector(applicationContext).also {
                    detector = it
                }

                val result = activeDetector.detect(bitmap)
                val faceCount = result.faces.size

                val live = if (includeLiveness) {
                    try {
                        result.faces.singleOrNull()?.let { face ->
                            val activeMiniFas = miniFasDetector
                                ?: MiniFasDetector(applicationContext).also {
                                    miniFasDetector = it
                                }

                            activeMiniFas.detect(bitmap, RectF(face.box))
                        }
                    } catch (error: Exception) {
                        Log.e("FACE_BINDER", "远程 MiniFAS 推理失败", error)
                        null
                    }
                } else {
                    null
                }

                val recognitionMessage = if (includeLiveness) {
                    val framePassed = faceCount == 1 &&
                            live != null &&
                            live.category == 1 &&
                            live.liveScore >= 0.80

                    consecutiveLiveResults = if (framePassed) {
                        (consecutiveLiveResults + 1).coerceAtMost(3)
                    } else {
                        0
                    }

                    when {
                        consecutiveLiveResults < 3 && register ->
                            "本次未注册，请正对前摄，等待活体通过后重试"

                        consecutiveLiveResults < 3 ->
                            "等待活体通过（$consecutiveLiveResults/3）"

                        else -> try {
                            val activeRecognizer = recognizer
                                ?: EdgeFaceRecognizer(applicationContext).also {
                                    recognizer = it
                                }

                            activeRecognizer.analyze(bitmap, result.faces, register)
                        } catch (error: Exception) {
                            Log.e("FACE_BINDER", "远程 EdgeFace 处理失败", error)
                            "远程识别失败，请查看 Logcat"
                        }
                    }
                } else {
                    null
                }

                // 每张脸包含 4 个框坐标、10 个关键点坐标和 1 个置信度。
                val faceData = FloatArray(faceCount * 15)
                result.faces.forEachIndexed { index, face ->
                    val offset = index * 15
                    faceData[offset] = face.box.left
                    faceData[offset + 1] = face.box.top
                    faceData[offset + 2] = face.box.right
                    faceData[offset + 3] = face.box.bottom
                    face.points.copyInto(faceData, destinationOffset = offset + 4)
                    faceData[offset + 14] = face.score
                }

                Bundle().apply {
                    putBoolean("ok", true)
                    putLong("pipelineStartNs", pipelineStartNs)
                    putLong("pipelineEndNs", SystemClock.elapsedRealtimeNanos())
                    putString("inferenceThread", Thread.currentThread().name)
                    putInt("inferencePid", Process.myPid())
                    putInt("width", bitmap.width)
                    putInt("height", bitmap.height)
                    putInt("faceCount", faceCount)
                    putFloatArray("faceData", faceData)
                    putFloat("bestScore", result.faces.maxOfOrNull { it.score } ?: 0f)
                    putDouble("inferenceMs", result.inferenceMs)
                    putString("recognitionMessage", recognitionMessage)

                    putBoolean("hasLiveResult", live != null)
                    if (live != null) {
                        putInt("liveCategory", live.category)
                        putDouble("liveScore", live.liveScore)
                        putDouble("liveInferenceMs", live.inferenceMs)
                    }
                }
            }
        } finally {
            bitmap.recycle()
        }
    }

    override fun onBind(intent: Intent): IBinder = binder

    override fun onUnbind(intent: Intent): Boolean {
        synchronized(detectorLock) {
            consecutiveLiveResults = 0
        }
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        try {
            synchronized(detectorLock) {
                destroyed = true

                val activeDetector = detector
                val activeMiniFas = miniFasDetector
                val activeRecognizer = recognizer
                detector = null
                miniFasDetector = null
                recognizer = null

                try {
                    activeDetector?.close()
                } finally {
                    try {
                        activeMiniFas?.close()
                    } finally {
                        activeRecognizer?.close()
                    }
                }
            }
        } finally {
            super.onDestroy()
        }
    }
}