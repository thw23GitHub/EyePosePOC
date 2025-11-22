package com.example.eyeposepoc

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * 使用 MediaPipe FaceLandmarker 做眼位识别：
 * 1. 检测面部 landmarks（478 点）
 * 2. 计算左右眼 dx/dy（基于图像像素，不用 EXIF / metadata）
 * 3. 使用 9 个方向质心做最近邻分类（upLeft/up/.../downRight）
 * 4. 以双眼中心为基准做 2:1 裁剪，并保存 JPEG
 *
 * 特别说明：
 * - 所有计算基于 Bitmap 中的像素坐标。如果你用软件把图片左右翻转，
 *   dx 会自动变号（左 → 右），分类结果也会随之变化，完全符合“看到什么就识别什么”的要求。
 */
class EyePoseProcessor(private val context: Context) {

    companion object {
        private const val TAG = "EyePoseProcessor"
        private const val MODEL_FILE = "face_landmarker.task"

        // 虹膜与眼睛外轮廓索引（refine_landmarks = true）
        private val LEFT_IRIS = arrayOf(474, 475, 476, 477)
        private val RIGHT_IRIS = arrayOf(469, 470, 471, 472)

        private val LEFT_EYE = arrayOf(
            362, 382, 381, 380, 374, 373, 390, 249,
            263, 466, 388, 387, 386, 385, 384, 398
        )

        private val RIGHT_EYE = arrayOf(
            33, 7, 163, 144, 145, 153, 154, 155,
            133, 173, 157, 158, 159, 160, 161, 246
        )

        /**
         * 方向质心：来自你刚才标定的 9 张基准图（顺序：upLeft → up → upRight → left → center → right → downLeft → down → downRight）
         * 这些值是“视觉上看到”的 dx/dy，不依赖任何元数据。
         */
        private data class DirectionCentroid(
            val dir: String,
            val dx: Float,
            val dy: Float
        )

        private val CENTROIDS = listOf(
            DirectionCentroid("upLeft",   -0.2239f, -0.1593f),
            DirectionCentroid("up",       -0.0138f, -0.1802f),
            DirectionCentroid("upRight",   0.2333f, -0.0926f),
            DirectionCentroid("left",     -0.2755f, -0.0615f),
            DirectionCentroid("center",   -0.0084f, -0.1152f),
            DirectionCentroid("right",     0.2231f, -0.0888f),
            DirectionCentroid("downLeft", -0.0842f, -0.0564f),
            DirectionCentroid("down",      0.0105f, -0.1093f),
            DirectionCentroid("downRight", 0.1477f, -0.0427f)
        )

        // 一个大致的“特征尺度”，用于把距离映射成置信度（纯经验值，可以后再微调）
        private const val FEATURE_SCALE = 0.4f
    }

    data class EyePoseResult(
        val direction: String,
        val dx: Double,
        val dy: Double,
        val confidence: Double,
        val croppedPath: String?,   // 2:1 裁剪后图片文件路径
        val landmarksCount: Int,
        val error: String? = null
    )

    private val faceLandmarker: FaceLandmarker by lazy { createFaceLandmarker() }

    private fun createFaceLandmarker(): FaceLandmarker {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(MODEL_FILE)
            .build()

        val options = FaceLandmarker.FaceLandmarkerOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setMinFaceDetectionConfidence(0.5f)
            .setMinFacePresenceConfidence(0.5f)
            .setMinTrackingConfidence(0.5f)
            .setNumFaces(1)
            .build()

        return FaceLandmarker.createFromOptions(context, options)
    }

    /** 调试用：返回可读文字 */
    fun detect(bitmap: Bitmap): String {
        val result = analyze(bitmap)
        return formatResult(result)
    }

    /** 主接口：返回结构化结果 */
    fun analyze(bitmap: Bitmap): EyePoseResult {
        return try {
            val mpImage = toMpImage(bitmap)
            val result = faceLandmarker.detect(mpImage)
            buildEyePoseResult(result, bitmap)
        } catch (e: Exception) {
            Log.e(TAG, "analyze error: ${e.message}", e)
            EyePoseResult(
                direction = "center",
                dx = 0.0,
                dy = 0.0,
                confidence = 0.0,
                croppedPath = null,
                landmarksCount = 0,
                error = e.message
            )
        }
    }

    private fun toMpImage(bitmap: Bitmap): MPImage {
        val bmp = if (bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        } else bitmap
        return BitmapImageBuilder(bmp).build()
    }

    // ---------- 校准模式（保留，方便以后继续调参） ----------

    fun calibrate(samples: List<Pair<String, Bitmap>>): String {
        val jsonSamples = JSONArray()
        var matched = 0

        samples.forEachIndexed { index, (fileName, bitmap) ->
            val result = analyze(bitmap)

            // 这里 expectedDirection 依旧留空，由你外部按顺序解释
            val expected = null

            val match = false  // 是否匹配由外部工具根据顺序判断，这里统一写 false

            if (match) matched++

            val obj = JSONObject().apply {
                put("index", index)
                put("fileName", fileName)
                put("expectedDirection", expected ?: JSONObject.NULL)
                put("predictedDirection", result.direction)
                put("dx", result.dx)
                put("dy", result.dy)
                put("confidence", result.confidence)
                put("match", match)
                put("error", result.error ?: JSONObject.NULL)
                put("croppedPath", result.croppedPath ?: JSONObject.NULL)
            }
            jsonSamples.put(obj)
        }

        val total = samples.size
        val accuracy = if (total > 0) {
            matched.toDouble() * 100.0 / total.toDouble()
        } else 0.0

        val summary = JSONObject().apply {
            put("total", total)
            put("matched", matched)
            put("accuracyPercent", String.format("%.1f", accuracy))
        }

        return JSONObject().apply {
            put("samples", jsonSamples)
            put("summary", summary)
        }.toString(2)
    }

    // ---------- 内部实现 ----------

    private data class EyeInfo(
        val eyeCenterX: Float,
        val eyeCenterY: Float,
        val irisCenterX: Float,
        val irisCenterY: Float,
        val eyeWidth: Float,
        val eyeHeight: Float,
    )

    private fun buildEyePoseResult(
        result: FaceLandmarkerResult?,
        bitmap: Bitmap
    ): EyePoseResult {
        if (result == null) {
            return EyePoseResult(
                direction = "center",
                dx = 0.0,
                dy = 0.0,
                confidence = 0.0,
                croppedPath = null,
                landmarksCount = 0,
                error = "未检测到人脸"
            )
        }

        val faces = result.faceLandmarks()?.map { it.toList() }.orEmpty()
        if (faces.isEmpty()) {
            return EyePoseResult(
                direction = "center",
                dx = 0.0,
                dy = 0.0,
                confidence = 0.0,
                croppedPath = null,
                landmarksCount = 0,
                error = "未检测到人脸"
            )
        }

        val landmarks = faces[0]
        val w = bitmap.width.toFloat()
        val h = bitmap.height.toFloat()

        val leftEye = computeEyeInfo(landmarks, LEFT_EYE, LEFT_IRIS, w, h)
        val rightEye = computeEyeInfo(landmarks, RIGHT_EYE, RIGHT_IRIS, w, h)

        if (leftEye == null || rightEye == null) {
            return EyePoseResult(
                direction = "center",
                dx = 0.0,
                dy = 0.0,
                confidence = 0.0,
                croppedPath = null,
                landmarksCount = landmarks.size,
                error = "未能可靠检测到双眼/虹膜"
            )
        }

        val (dxL, dyL) = computeDxDy(leftEye)
        val (dxR, dyR) = computeDxDy(rightEye)

        if (dxL == null || dyL == null || dxR == null || dyR == null) {
            return EyePoseResult(
                direction = "center",
                dx = 0.0,
                dy = 0.0,
                confidence = 0.0,
                croppedPath = null,
                landmarksCount = landmarks.size,
                error = "dx/dy 计算失败"
            )
        }

        // 平均左右眼的偏移
        val dx = (dxL + dxR) / 2.0
        val dy = (dyL + dyR) / 2.0

        // 使用视觉质心最近邻分类器
        val (direction, confidence) = classifyDirection(dx.toFloat(), dy.toFloat())

        val eyesCenterY = (leftEye.eyeCenterY + rightEye.eyeCenterY) / 2f
        val croppedPath = saveFaceCrop(bitmap, landmarks, eyesCenterY)

        return EyePoseResult(
            direction = direction,
            dx = dx,
            dy = dy,
            confidence = confidence,
            croppedPath = croppedPath,
            landmarksCount = landmarks.size,
            error = null
        )
    }

    private fun computeEyeInfo(
        landmarks: List<NormalizedLandmark>,
        eyeIdx: Array<Int>,
        irisIdx: Array<Int>,
        w: Float,
        h: Float
    ): EyeInfo? {
        val eyePoints = eyeIdx.mapNotNull { idx ->
            landmarks.getOrNull(idx)?.let { lm ->
                Pair(lm.x() * w, lm.y() * h)
            }
        }
        if (eyePoints.isEmpty()) return null

        val xs = eyePoints.map { it.first }
        val ys = eyePoints.map { it.second }

        val minX = xs.minOrNull() ?: return null
        val maxX = xs.maxOrNull() ?: return null
        val minY = ys.minOrNull() ?: return null
        val maxY = ys.maxOrNull() ?: return null

        val eyeWidth = maxX - minX
        val eyeHeight = maxY - minY
        if (eyeWidth <= 0f || eyeHeight <= 0f) return null

        val eyeCenterX = (minX + maxX) / 2f
        val eyeCenterY = (minY + maxY) / 2f

        val irisPoints = irisIdx.mapNotNull { idx ->
            landmarks.getOrNull(idx)?.let { lm ->
                Pair(lm.x() * w, lm.y() * h)
            }
        }
        if (irisPoints.isEmpty()) return null

        val irisCenterX = irisPoints.map { it.first }.average().toFloat()
        val irisCenterY = irisPoints.map { it.second }.average().toFloat()

        return EyeInfo(
            eyeCenterX = eyeCenterX,
            eyeCenterY = eyeCenterY,
            irisCenterX = irisCenterX,
            irisCenterY = irisCenterY,
            eyeWidth = eyeWidth,
            eyeHeight = eyeHeight
        )
    }

    private fun computeDxDy(info: EyeInfo): Pair<Double?, Double?> {
        if (info.eyeWidth <= 0f || info.eyeHeight <= 0f) return Pair(null, null)

        // dx、dy 完全基于像素坐标，不读任何 metadata
        val dx = (info.irisCenterX - info.eyeCenterX) / info.eyeWidth
        val dy = (info.irisCenterY - info.eyeCenterY) / info.eyeHeight

        return Pair(dx.toDouble(), dy.toDouble())
    }

    /**
     * 使用 9 个方向的质心做最近邻分类。
     * 只看当前 dx/dy 与各质心的欧氏距离，距离最近的方向即为输出方向。
     * 置信度根据“距离有多近”简单映射到 [0.2, 1.0]。
     */
    private fun classifyDirection(dx: Float, dy: Float): Pair<String, Double> {
        var bestDir = "center"
        var bestDist2 = Float.MAX_VALUE

        for (c in CENTROIDS) {
            val ddx = dx - c.dx
            val ddy = dy - c.dy
            val dist2 = ddx * ddx + ddy * ddy
            if (dist2 < bestDist2) {
                bestDist2 = dist2
                bestDir = c.dir
            }
        }

        val dist = sqrt(bestDist2)
        // 简单的置信度映射：距离越近，置信度越高
        val raw = 1.0f / (1.0f + dist / FEATURE_SCALE)
        val confidence = raw.coerceIn(0.2f, 1.0f).toDouble()

        return bestDir to confidence
    }

    /**
     * 2:1 裁剪（宽:高）：
     * 高度使用 faceHeight 的 35%，中心在双眼中心，主要覆盖眉毛+眼睛+鼻梁上部。
     * 这种构图与医疗九宫格（例如 Output_Sample.jpg）的取景风格一致。
     */
    private fun saveFaceCrop(
        bitmap: Bitmap,
        landmarks: List<NormalizedLandmark>,
        eyesCenterY: Float
    ): String? {
        if (landmarks.isEmpty()) return null

        val w = bitmap.width.toFloat()
        val h = bitmap.height.toFloat()

        val xs = landmarks.map { it.x() * w }
        val ys = landmarks.map { it.y() * h }

        val minX = xs.minOrNull() ?: return null
        val maxX = xs.maxOrNull() ?: return null
        val minY = ys.minOrNull() ?: return null
        val maxY = ys.maxOrNull() ?: return null

        val faceHeight = maxY - minY
        if (faceHeight <= 0f) return null

        var newHeight = faceHeight * 0.35f
        var newWidth = newHeight * 2.0f

        if (newWidth > w) {
            newWidth = w
            newHeight = newWidth / 2f
        }

        val centerX = (minX + maxX) / 2f
        val centerY = eyesCenterY

        var cropLeft = centerX - newWidth / 2f
        var cropRight = centerX + newWidth / 2f
        var cropTop = centerY - newHeight / 2f
        var cropBottom = centerY + newHeight / 2f

        cropLeft = cropLeft.coerceIn(0f, w - 1f)
        cropRight = cropRight.coerceIn(cropLeft + 1f, w)
        cropTop = cropTop.coerceIn(0f, h - 1f)
        cropBottom = cropBottom.coerceIn(cropTop + 1f, h)

        val cropWidth = (cropRight - cropLeft).toInt()
        val cropHeight = (cropBottom - cropTop).toInt()
        if (cropWidth <= 0 || cropHeight <= 0) return null

        return try {
            val cropped = Bitmap.createBitmap(
                bitmap,
                cropLeft.toInt(),
                cropTop.toInt(),
                cropWidth,
                cropHeight
            )

            val dir = File(context.cacheDir, "crops")
            if (!dir.exists()) dir.mkdirs()
            val file = File(dir, "crop_${System.currentTimeMillis()}.jpg")
            FileOutputStream(file).use { out ->
                cropped.compress(Bitmap.CompressFormat.JPEG, 90, out)
            }
            file.absolutePath
        } catch (e: IllegalArgumentException) {
            Log.e(TAG, "crop error: ${e.message}", e)
            null
        } catch (e: IOException) {
            Log.e(TAG, "save crop error: ${e.message}", e)
            null
        }
    }

    private fun formatResult(result: EyePoseResult): String = buildString {
        if (result.error != null) {
            appendLine("识别失败/不可靠：${result.error}")
            return@buildString
        }
        appendLine("成功检测到 ${result.landmarksCount} 个关键点")
        appendLine("方向：${result.direction}")
        appendLine("dx = ${"%.3f".format(result.dx)}, dy = ${"%.3f".format(result.dy)}")
        appendLine("置信度 = ${"%.2f".format(result.confidence)}")
        append("裁剪文件：${result.croppedPath ?: "未生成"}")
    }
}