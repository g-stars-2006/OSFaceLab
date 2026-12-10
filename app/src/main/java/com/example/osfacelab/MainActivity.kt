package com.example.osfacelab
import android.graphics.RectF
import android.graphics.BitmapFactory
import android.os.SystemClock
import java.io.ByteArrayOutputStream
import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.IBinder
import android.os.Process
import android.os.RemoteException
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.camera.view.transform.CoordinateTransform
import androidx.camera.view.transform.ImageProxyTransformFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.doOnLayout
import com.example.osfacelab.ui.theme.OSFaceLabTheme
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

@androidx.annotation.OptIn(androidx.camera.view.TransformExperimental::class)
class MainActivity : ComponentActivity() {
    private val frameExecutor = Executors.newSingleThreadExecutor { task ->
        Thread(task, "camera-frame-analysis")
    }

    private val frameCount = mutableStateOf(0L)
    private var miniFasDetector: MiniFasDetector? = null

    private var consecutiveLiveResults = 0

    private val liveResult = mutableStateOf<MiniFasDetector.Result?>(null)

    private fun updateLiveResult(result: MiniFasDetector.Result?) {
        runOnUiThread {
            if (!isDestroyed) {
                liveResult.value = result
            }
        }
    }

    private val status = mutableStateOf("等待相机权限")
    private val faces = mutableStateOf<List<ScrfdFace>>(emptyList())
    private val inferenceMs = mutableStateOf<Double?>(null)

    private lateinit var previewView: PreviewView
    private var cameraProvider: ProcessCameraProvider? = null
    private var preview: Preview? = null
    private var imageAnalysis: ImageAnalysis? = null

    // 在相机分析线程上初始化、使用和关闭检测器。
    private var detector: ScrfdDetector? = null
    private var recognizer: EdgeFaceRecognizer? = null
    private val registerRequested = AtomicBoolean(false)
    private val recognitionText = mutableStateOf("等待人脸")
    private var receivedFrames = 0L
    private var detectionFailed = false

    private val sourceTransformFactory = ImageProxyTransformFactory().apply {
        setUsingRotationDegrees(true)
    }

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            status.value = "请在系统设置中允许相机权限，再重新打开 App"
        }
    }

    private var faceServiceBound = false
    private val useRemoteScrfd = false

    @Volatile
    private var remoteFaceService: IFaceInferenceService? = null

    private data class FrameDetection(
        val faces: List<ScrfdFace>,
        val inferenceMs: Double,
        val live: MiniFasDetector.Result? = null,
        val recognitionMessage: String? = null
    )
    private val faceServiceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) {
            val service = IFaceInferenceService.Stub.asInterface(binder)
            remoteFaceService = service

            Thread({
                try {
                    val uiPid = Process.myPid()
                    val servicePid = service.getServicePid()
                    Log.i(
                        "FACE_BINDER",
                        "uiPid=$uiPid, servicePid=$servicePid, crossProcess=${uiPid != servicePid}"
                    )
                   // testRemoteScrfdFrame(service, servicePid)
                } catch (error: Exception) {
                    Log.e("FACE_BINDER", "远程 SCRFD 测试失败", error)
                }
            }, "face-binder-check").start()
        }

        override fun onServiceDisconnected(name: ComponentName) {
            remoteFaceService = null
            Log.w("FACE_BINDER", "AI 服务连接断开")
        }
    }
    private fun testRemoteScrfdFrame(
        service: IFaceInferenceService,
        expectedServicePid: Int
    ) {
        val original = assets.open("test_face.jpg").use { input ->
            BitmapFactory.decodeStream(input)
        } ?: error("无法解码 test_face.jpg")

        val jpeg = try {
            val scale = minOf(1.0, 640.0 / maxOf(original.width, original.height))
            val width = (original.width * scale).toInt().coerceAtLeast(1)
            val height = (original.height * scale).toInt().coerceAtLeast(1)
            val resized = Bitmap.createScaledBitmap(original, width, height, true)

            try {
                ByteArrayOutputStream().use { output ->
                    check(resized.compress(Bitmap.CompressFormat.JPEG, 80, output)) {
                        "JPEG 编码失败"
                    }
                    output.toByteArray()
                }
            } finally {
                if (resized !== original) resized.recycle()
            }
        } finally {
            original.recycle()
        }

        check(jpeg.size <= 256 * 1024) { "测试 JPEG 超过 256 KiB" }

        val start = SystemClock.elapsedRealtimeNanos()
        val result = service.detectFrame(jpeg, false)
        val callMs = (SystemClock.elapsedRealtimeNanos() - start) / 1_000_000.0

        check(result.getBoolean("ok")) {
            result.getString("error") ?: "远程帧检测失败"
        }

        val inferencePid = result.getInt("inferencePid")
        check(inferencePid == expectedServicePid && inferencePid != Process.myPid()) {
            "推理进程不符合预期：inferencePid=$inferencePid"
        }

        val faceCount = result.getInt("faceCount")
        val data = checkNotNull(result.getFloatArray("faceData"))
        check(data.size == faceCount * 15) { "人脸坐标数据长度异常" }

        Log.i(
            "FACE_BINDER",
            "SCRFD_FRAME status=OK, inferencePid=$inferencePid, faces=$faceCount, " +
                    "image=${result.getInt("width")}x${result.getInt("height")}, " +
                    "inferenceMs=${result.getDouble("inferenceMs")}, callMs=$callMs"
        )

        repeat(faceCount) { index ->
            val offset = index * 15
            val box = data.copyOfRange(offset, offset + 4)
            val points = data.copyOfRange(offset + 4, offset + 14)

            Log.i(
                "FACE_BINDER",
                "SCRFD_FRAME face=${index + 1}, box=${box.contentToString()}, " +
                        "points=${points.contentToString()}, score=${data[offset + 14]}"
            )
        }
    }
    override fun onStart() {
        super.onStart()
        if (!useRemoteScrfd) return
        faceServiceBound = bindService(
            Intent(this, FaceInferenceService::class.java),
            faceServiceConnection,
            Context.BIND_AUTO_CREATE
        )
        if (!faceServiceBound) {
            Log.e("FACE_BINDER", "无法绑定 AI 服务，请检查 Manifest")
        }
    }

    override fun onStop() {
        remoteFaceService = null
        if (faceServiceBound) {
            unbindService(faceServiceConnection)
            faceServiceBound = false
        }
        super.onStop()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        Thread({
            try {
                MiniFasStaticTest.run(applicationContext)
            } catch (error: Exception) {
                Log.e("MINIFAS_TEST", "活体静态对照失败", error)
            }
        }, "minifas-static-test").start()

        previewView = PreviewView(this).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }

        setContent {
            OSFaceLabTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(innerPadding)
                            .padding(12.dp)
                    ) {
                        Text(status.value)
                        Text("已分析帧数：${frameCount.value}")
                        Text(recognitionText.value)

                        val live = liveResult.value
                        Text(
                            text = if (live == null) {
                                "活体检测：等待单张人脸"
                            } else {
                                String.format(
                                    Locale.US,
                                    "活体类别 %d · 真人分数 %.3f · 推理 %.1f ms",
                                    live.category,
                                    live.liveScore,
                                    live.inferenceMs
                                )
                            }
                        )

                        Row {
                            Button(
                                onClick = {
                                    registerRequested.set(true)
                                    recognitionText.value = "请正对前摄，正在采集注册特征"
                                }
                            ) {
                                Text("注册本人")
                            }

                            Button(
                                onClick = {
                                    if (useRemoteScrfd) {
                                        deleteRemoteTemplate()
                                    } else {
                                        registerRequested.set(false)

                                        frameExecutor.execute {
                                            val message = try {
                                                val activeRecognizer = recognizer
                                                    ?: EdgeFaceRecognizer(applicationContext).also {
                                                        recognizer = it
                                                    }

                                                activeRecognizer.deleteTemplate()
                                                consecutiveLiveResults = 0
                                                "模板已删除"
                                            } catch (error: Exception) {
                                                Log.e("OSFaceLab", "本地删除模板失败", error)
                                                "删除模板失败，请查看 Logcat"
                                            }

                                            runOnUiThread {
                                                if (!isDestroyed) {
                                                    recognitionText.value = message
                                                }
                                            }
                                        }
                                    }
                                }
                            ) {
                                Text("删除模板")
                            }
                        }

                        inferenceMs.value?.let { elapsed ->
                            val score = faces.value.firstOrNull()?.score
                            val scoreText = score?.let {
                                String.format(Locale.US, "%.3f", it)
                            } ?: "—"
                            val timeText = String.format(Locale.US, "%.1f", elapsed)
                            Text("人脸：${faces.value.size}  最高置信度：$scoreText")
                            Text("ONNX 推理：$timeText ms")
                        }

                        Box(Modifier.fillMaxWidth().weight(1f)) {
                            AndroidView(
                                factory = { previewView },
                                modifier = Modifier.fillMaxSize()
                            )
                            Canvas(Modifier.matchParentSize()) {
                                for (face in faces.value) {
                                    val box = face.box
                                    drawRect(
                                        color = Color.Green,
                                        topLeft = Offset(box.left, box.top),
                                        size = Size(box.width(), box.height()),
                                        style = Stroke(width = 2.dp.toPx())
                                    )
                                    for (index in face.points.indices step 2) {
                                        drawCircle(
                                            color = Color.Red,
                                            radius = 3.dp.toPx(),
                                            center = Offset(
                                                face.points[index],
                                                face.points[index + 1]
                                            )
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        status.value = "正在启动前置摄像头"

        previewView.doOnLayout {
            if (isDestroyed) return@doOnLayout
            val providerFuture = ProcessCameraProvider.getInstance(this)

            providerFuture.addListener({
                if (isDestroyed) return@addListener

                try {
                    val provider = providerFuture.get()
                    val frontCamera = CameraSelector.DEFAULT_FRONT_CAMERA
                    if (!provider.hasCamera(frontCamera)) {
                        status.value = "当前设备没有可用的前置摄像头"
                        return@addListener
                    }

                    val viewPort = checkNotNull(previewView.viewPort) {
                        "相机预览尚未完成布局"
                    }
                    val cameraPreview = Preview.Builder().build().apply {
                        setSurfaceProvider(previewView.surfaceProvider)
                    }
                    val analysis = ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()

                    cameraProvider = provider
                    preview = cameraPreview
                    imageAnalysis = analysis
                    analysis.setAnalyzer(frameExecutor, ::analyze)

                    val useCases = UseCaseGroup.Builder()
                        .setViewPort(viewPort)
                        .addUseCase(cameraPreview)
                        .addUseCase(analysis)
                        .build()

                    provider.bindToLifecycle(this, frontCamera, useCases)
                    status.value = "前置摄像头已启动"
                } catch (error: Exception) {
                    Log.e("OSFaceLab", "相机启动失败", error)
                    status.value = "相机启动失败：${error.message}"
                }
            }, ContextCompat.getMainExecutor(this))
        }
    }
    private fun deleteRemoteTemplate() {
        registerRequested.set(false)

        frameExecutor.execute {
            val service = remoteFaceService
            val message = if (service == null) {
                "AI 服务尚未连接，请稍后再试"
            } else {
                try {
                    service.deleteTemplate()
                } catch (error: android.os.RemoteException) {
                    Log.e("FACE_BINDER", "删除模板 Binder 调用失败", error)
                    "删除模板失败，请稍后再试"
                }
            }

            runOnUiThread {
                if (!isDestroyed) {
                    recognitionText.value = message
                }
            }
        }
    }
    private fun detectRemoteFrame(
        upright: Bitmap,
        service: IFaceInferenceService,
        frameNumber: Long,
        register: Boolean
    ): FrameDetection {
        val encodeStart = SystemClock.elapsedRealtimeNanos()

        val scale = minOf(1.0, 640.0 / maxOf(upright.width, upright.height))
        val width = (upright.width * scale).toInt().coerceAtLeast(1)
        val height = (upright.height * scale).toInt().coerceAtLeast(1)
        val resized = Bitmap.createScaledBitmap(upright, width, height, true)

        val jpeg = try {
            ByteArrayOutputStream().use { output ->
                check(resized.compress(Bitmap.CompressFormat.JPEG, 80, output)) {
                    "JPEG 编码失败"
                }
                output.toByteArray()
            }
        } finally {
            if (resized !== upright) resized.recycle()
        }

        check(jpeg.isNotEmpty() && jpeg.size <= 256 * 1024) {
            "相机帧 JPEG 大小异常：${jpeg.size} 字节"
        }

        val callStart = SystemClock.elapsedRealtimeNanos()
        val reply = service.detectFrame(jpeg, register)
        val callMs = (SystemClock.elapsedRealtimeNanos() - callStart) / 1_000_000.0
        val encodeMs = (callStart - encodeStart) / 1_000_000.0

        check(reply.getBoolean("ok")) {
            reply.getString("error") ?: "远程 SCRFD 推理失败"
        }

        val inferencePid = reply.getInt("inferencePid")
        check(inferencePid > 0 && inferencePid != Process.myPid()) {
            "远程推理 PID 异常：$inferencePid"
        }

        val remoteWidth = reply.getInt("width")
        val remoteHeight = reply.getInt("height")
        check(remoteWidth == width && remoteHeight == height) {
            "服务端图像尺寸与发送尺寸不一致"
        }

        val faceCount = reply.getInt("faceCount")
        val data = checkNotNull(reply.getFloatArray("faceData"))
        check(data.size % 15 == 0 && faceCount == data.size / 15) {
            "远程人脸坐标数据长度异常"
        }

        val scaleX = upright.width.toFloat() / remoteWidth
        val scaleY = upright.height.toFloat() / remoteHeight

        val detectedFaces = List(faceCount) { index ->
            val offset = index * 15
            val box = RectF(
                data[offset] * scaleX,
                data[offset + 1] * scaleY,
                data[offset + 2] * scaleX,
                data[offset + 3] * scaleY
            )
            val points = FloatArray(10) { pointIndex ->
                val coordinate = data[offset + 4 + pointIndex]
                coordinate * if (pointIndex % 2 == 0) scaleX else scaleY
            }

            ScrfdFace(
                box = box,
                points = points,
                score = data[offset + 14]
            )
        }

        val modelMs = reply.getDouble("inferenceMs")
        if (frameNumber % 30L == 0L) {
            Log.i(
                "FACE_BINDER",
                "SCRFD_LIVE uiPid=${Process.myPid()}, inferencePid=$inferencePid, " +
                        "faces=$faceCount, jpegBytes=${jpeg.size}, " +
                        "encodeMs=$encodeMs, inferenceMs=$modelMs, callMs=$callMs"
            )
        }
        val live = if (reply.getBoolean("hasLiveResult")) {
            MiniFasDetector.Result(
                category = reply.getInt("liveCategory"),
                liveScore = reply.getDouble("liveScore"),
                inferenceMs = reply.getDouble("liveInferenceMs")
            )
        } else {
            null
        }

        if (frameNumber % 30L == 0L) {
            Log.i(
                "FACE_BINDER",
                "MINIFAS_REMOTE uiPid=${Process.myPid()}, inferencePid=$inferencePid, " +
                        "faces=$faceCount, live=$live"
            )
        }

        val recognitionMessage = reply.getString("recognitionMessage")

        if (frameNumber % 30L == 0L) {
            Log.i(
                "FACE_BINDER",
                "EDGEFACE_REMOTE inferencePid=$inferencePid, result=$recognitionMessage"
            )
        }

        return FrameDetection(detectedFaces, modelMs, live, recognitionMessage)
    }
    private fun analyze(image: ImageProxy) {
        try {
            val count = ++receivedFrames
            if (count == 1L || count % 10L == 0L) {
                runOnUiThread {
                    if (!isDestroyed) frameCount.value = count
                }
            }
            if (count % 5L != 0L || detectionFailed) return
            val perfStartNs = SystemClock.elapsedRealtimeNanos()
            val source = sourceTransformFactory.getOutputTransform(image)
            val rotation = image.imageInfo.rotationDegrees
            val bitmap = image.toBitmap()

            val result = try {
                val upright = if (rotation == 0) {
                    bitmap
                } else {
                    val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                    Bitmap.createBitmap(
                        bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true
                    )
                }

                try {
                    val register = registerRequested.getAndSet(false)

                    val detection = if (useRemoteScrfd) {
                        try {
                            val service = checkNotNull(remoteFaceService) {
                                "AI 服务尚未连接"
                            }
                            detectRemoteFrame(
                                upright,
                                service,
                                frameNumber = count,
                                register = register
                            )
                        } catch (error: Exception) {
                            consecutiveLiveResults = 0
                            registerRequested.set(false)

                            if (count % 30L == 0L) {
                                Log.w("FACE_BINDER", "SCRFD_LIVE 本帧远程检测失败", error)
                            }

                            runOnUiThread {
                                if (!isDestroyed) {
                                    faces.value = emptyList()
                                    liveResult.value = null
                                    inferenceMs.value = null
                                    recognitionText.value = "远程检测暂不可用，请稍候"
                                }
                            }
                            return
                        }
                    } else {
                        val activeDetector = detector ?: ScrfdDetector(applicationContext)
                            .also { detector = it }
                        val local = activeDetector.detect(upright)
                        FrameDetection(local.faces, local.inferenceMs)
                    }

                    val live = if (useRemoteScrfd) {
                        detection.live
                    } else {
                        try {
                            detection.faces.singleOrNull()?.let { face ->
                                val activeMiniFas = miniFasDetector
                                    ?: MiniFasDetector(applicationContext).also {
                                        miniFasDetector = it
                                    }

                                activeMiniFas.detect(upright, android.graphics.RectF(face.box))
                            }
                        } catch (error: Exception) {
                            Log.e("MINIFAS_LIVE", "实时活体推理失败", error)
                            null
                        }
                    }

                    Log.i("MINIFAS_LIVE", "faces=${detection.faces.size}, live=$live")
                    updateLiveResult(live)

                    val currentFramePassed = detection.faces.size == 1 &&
                            live != null &&
                            live.category == 1 &&
                            live.liveScore >= 0.80

                    consecutiveLiveResults = if (currentFramePassed) {
                        (consecutiveLiveResults + 1).coerceAtMost(3)
                    } else {
                        0
                    }

                                        val message = when {
                        useRemoteScrfd ->
                            detection.recognitionMessage ?: "等待远程匹配结果"

                        consecutiveLiveResults < 3 && register ->
                            "本次未注册，请正对前摄，等待活体通过后重试"

                        consecutiveLiveResults < 3 ->
                            "等待活体通过（$consecutiveLiveResults/3）"

                        else -> try {
                            val active = recognizer ?: EdgeFaceRecognizer(applicationContext)
                                .also { recognizer = it }
                            active.analyze(upright, detection.faces, register)
                        } catch (error: Exception) {
                            Log.e("OSFaceLab", "实时身份识别失败", error)
                            "识别失败，请查看 Logcat"
                        }
                    }
                    val elapsedMs = (SystemClock.elapsedRealtimeNanos() - perfStartNs) / 1_000_000.0
                    val perfMode = if (useRemoteScrfd) "remote" else "local"

                    Log.i(
                        "FACE_PERF",
                        "mode=$perfMode frame=$count latencyMs=$elapsedMs"
                    )
                    runOnUiThread {
                        if (!isDestroyed) {
                            recognitionText.value = message
                        }
                    }

                    detection
                } finally {
                    if (upright !== bitmap) upright.recycle()
                }
            } finally {
                bitmap.recycle()
            }

            runOnUiThread {
                if (isDestroyed) return@runOnUiThread

                inferenceMs.value = result.inferenceMs
                val target = previewView.outputTransform
                if (target == null || result.faces.isEmpty()) {
                    faces.value = emptyList()
                    return@runOnUiThread
                }

                val transform = CoordinateTransform(source, target)
                result.faces.forEach { face ->
                    transform.mapRect(face.box)
                    transform.mapPoints(face.points)
                }
                faces.value = result.faces
            }
        } catch (error: Exception) {
            detectionFailed = true
            Log.e("OSFaceLab", "实时人脸检测失败", error)
            runOnUiThread {
                if (!isDestroyed) {
                    faces.value = emptyList()
                    inferenceMs.value = null
                    status.value = "人脸检测失败，请查看 Logcat"
                }
            }
        } finally {
            image.close()
        }
    }

    override fun onDestroy() {
        imageAnalysis?.clearAnalyzer()
        val cameraPreview = preview
        val analysis = imageAnalysis
        if (cameraPreview != null && analysis != null) {
            cameraProvider?.unbind(cameraPreview, analysis)
        }

        frameExecutor.execute {
            try {
                detector?.close()
            } finally {
                try {
                    recognizer?.close()
                } finally {
                    miniFasDetector?.close()
                    miniFasDetector = null
                }
            }
        }
        frameExecutor.shutdown()
        super.onDestroy()
    }
}