package com.example.eyeposepoc

import android.database.Cursor
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.eyeposepoc.ui.theme.EyePosePOCTheme

data class SelectedImage(
    val uri: Uri,
    val bitmap: Bitmap,
    val displayName: String
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            EyePosePOCTheme {
                MainScreen()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainScreen() {
    val context = LocalContext.current
    val clipboardManager = LocalClipboardManager.current
    val processor = remember { EyePoseProcessor(context) }

    var images by remember { mutableStateOf<List<SelectedImage>>(emptyList()) }
    var resultText by remember { mutableStateOf("请先选择图片（可多选，最多 9 张）") }

    // 9 宫格中的裁剪图（按固定顺序 0..8）
    // 0: upLeft, 1: up, 2: upRight, 3: left, 4: center, 5: right, 6: downLeft, 7: down, 8: downRight
    var gridBitmaps by remember { mutableStateOf(List<Bitmap?>(9) { null }) }
    var gridLabels by remember { mutableStateOf(List<String>(9) { "" }) }

    // 多选图片
    val pickImagesLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetMultipleContents()
    ) { uris: List<Uri> ->
        if (uris.isEmpty()) {
            images = emptyList()
            resultText = "未选择图片"
            gridBitmaps = List(9) { null }
            gridLabels = List(9) { "" }
            return@rememberLauncherForActivityResult
        }

        val resolver = context.contentResolver
        val newList = mutableListOf<SelectedImage>()

        for (uri in uris.take(9)) {
            try {
                val name = getDisplayName(
                    resolver.query(uri, null, null, null, null)
                ) ?: (uri.lastPathSegment ?: "unknown.jpg")

                resolver.openInputStream(uri)?.use { input ->
                    val bmp = BitmapFactory.decodeStream(input)
                    if (bmp != null) {
                        newList.add(
                            SelectedImage(
                                uri = uri,
                                bitmap = bmp,
                                displayName = name
                            )
                        )
                    }
                }
            } catch (_: Exception) {
            }
        }

        images = newList
        gridBitmaps = List(9) { null }
        gridLabels = List(9) { "" }

        resultText = if (images.isNotEmpty()) {
            "已选择 ${images.size} 张图片。\n" +
                    "如果用于基准标定，请按顺序选择：upLeft → up → upRight → left → center → right → downLeft → down → downRight。"
        } else {
            "无法解析所选图片，请重试。"
        }
    }

    Scaffold(
        topBar = { TopAppBar(title = { Text("Eye Pose POC - 3×3 Preview") }) },
        bottomBar = {
            // 使用系统导航栏内边距，把按钮整体往上抬，避免被底部手势条遮挡
            Surface(
                tonalElevation = 3.dp,
                modifier = Modifier
                    .windowInsetsPadding(WindowInsets.navigationBars)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                ) {
                    // 第一行：选择图片 + 识别并生成九宫格
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Button(
                            onClick = { pickImagesLauncher.launch("image/*") },
                            modifier = Modifier.weight(1f)
                        ) { Text("选择图片") }

                        Button(
                            onClick = {
                                if (images.isEmpty()) {
                                    resultText = "请先选择至少 1 张图片。"
                                    return@Button
                                }

                                // 识别所有图片，填充九宫格
                                val newGrid = MutableList<Bitmap?>(9) { null }
                                val newLabels = MutableList<String>(9) { "" }

                                val sb = StringBuilder()

                                images.forEachIndexed { index, sel ->
                                    val res = processor.analyze(sel.bitmap)

                                    sb.appendLine("【第 ${index + 1} 张：${sel.displayName}】")
                                    if (res.error != null) {
                                        sb.appendLine("识别失败：${res.error}")
                                    } else {
                                        sb.appendLine("方向：${res.direction}")
                                        sb.appendLine(
                                            "dx = ${"%.3f".format(res.dx)}, " +
                                                    "dy = ${"%.3f".format(res.dy)}"
                                        )
                                        sb.appendLine("置信度 = ${"%.3f".format(res.confidence)}")
                                        sb.appendLine("裁剪文件：${res.croppedPath ?: "未生成"}")
                                    }
                                    sb.appendLine()

                                    // 映射方向到 0..8 索引
                                    val idx = directionToIndex(res.direction)
                                    if (idx in 0..8) {
                                        if (newGrid[idx] == null) {
                                            val bmp = res.croppedPath?.let { path ->
                                                try {
                                                    BitmapFactory.decodeFile(path)
                                                } catch (_: Exception) {
                                                    null
                                                }
                                            } ?: sel.bitmap

                                            newGrid[idx] = bmp
                                            newLabels[idx] = res.direction
                                        }
                                        // 如果同一方向有多张图，目前保留第一张，忽略后面
                                    }
                                }

                                gridBitmaps = newGrid
                                gridLabels = newLabels
                                resultText = sb.toString().trimEnd()
                            },
                            modifier = Modifier.weight(1f)
                        ) { Text("识别并生成九宫格") }
                    }

                    Spacer(modifier = Modifier.height(8.dp))

                    // 第二行：校准 + 导出 JSON
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Button(
                            onClick = {
                                if (images.isEmpty()) {
                                    resultText = "请先选择至少 1 张图片（建议 9 张基准图）"
                                    return@Button
                                }

                                val samples = images.map { it.displayName to it.bitmap }
                                val json = processor.calibrate(samples)
                                resultText = json
                                Log.d("EyePoseCalibration", json)
                            },
                            modifier = Modifier.weight(1f)
                        ) { Text("校准并输出 JSON") }

                        Button(
                            onClick = {
                                val text = resultText.trim()
                                if (text.isNotEmpty()) {
                                    clipboardManager.setText(AnnotatedString(text))
                                    Toast.makeText(
                                        context,
                                        "内容已复制到剪贴板",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                } else {
                                    Toast.makeText(
                                        context,
                                        "当前没有可导出的内容",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                }
                            },
                            modifier = Modifier.weight(1f)
                        ) { Text("导出（复制 JSON 或结果）") }
                    }
                }
            }
        }
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .padding(horizontal = 16.dp, vertical = 8.dp)
                .verticalScroll(rememberScrollState())
        ) {
            if (images.isNotEmpty()) {
                Text(
                    text = "已选择 ${images.size} 张图片（最多取前 9 张）。",
                    style = MaterialTheme.typography.bodyMedium
                )
            } else {
                Text("尚未选择图片", style = MaterialTheme.typography.bodyMedium)
            }

            Spacer(modifier = Modifier.height(12.dp))

            // 九宫格预览
            Text(
                text = "九宫格预览（B 区布局）",
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold)
            )

            Spacer(modifier = Modifier.height(8.dp))

            NineGridPreview(
                bitmaps = gridBitmaps,
                labels = gridLabels
            )

            Spacer(modifier = Modifier.height(16.dp))

            Text(
                text = "识别结果 / JSON 输出",
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold)
            )

            Spacer(modifier = Modifier.height(8.dp))

            Text(
                text = resultText,
                style = MaterialTheme.typography.bodyMedium
            )

            Spacer(modifier = Modifier.height(80.dp))
        }
    }
}

/**
 * 九宫格预览：
 * 0: upLeft, 1: up, 2: upRight
 * 3: left,   4: center, 5: right
 * 6: downLeft,7: down,   8: downRight
 */
@Composable
fun NineGridPreview(
    bitmaps: List<Bitmap?>,
    labels: List<String>
) {
    val indexToName = listOf(
        "upLeft", "up", "upRight",
        "left", "center", "right",
        "downLeft", "down", "downRight"
    )

    Column(
        modifier = Modifier
            .fillMaxWidth()
    ) {
        for (row in 0 until 3) {
            Row(
                modifier = Modifier
                    .fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                for (col in 0 until 3) {
                    val idx = row * 3 + col
                    val bmp = bitmaps.getOrNull(idx)
                    val label = labels.getOrNull(idx).takeUnless { it.isNullOrBlank() }
                        ?: indexToName[idx]

                    Card(
                        modifier = Modifier
                            .weight(1f)
                            .aspectRatio(2f), // 每个格子保持 2:1，符合裁剪比例
                        elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
                    ) {
                        Box(
                            modifier = Modifier.fillMaxSize(),
                            contentAlignment = Alignment.Center
                        ) {
                            if (bmp != null) {
                                Image(
                                    bitmap = bmp.asImageBitmap(),
                                    contentDescription = "cell-$label",
                                    modifier = Modifier.fillMaxSize()
                                )
                            } else {
                                Text(
                                    text = label,
                                    style = MaterialTheme.typography.bodySmall
                                )
                            }
                        }
                    }
                }
            }
            if (row < 2) {
                Spacer(modifier = Modifier.height(8.dp))
            }
        }
    }
}

/**
 * 从 Cursor 中安全地读取 DISPLAY_NAME
 */
private fun getDisplayName(cursor: Cursor?): String? {
    if (cursor == null) return null
    return try {
        var name: String? = null
        if (cursor.moveToFirst()) {
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0) {
                name = cursor.getString(idx)
            }
        }
        name
    } finally {
        cursor.close()
    }
}

/**
 * 将方向字符串映射到 0..8 的九宫格索引
 */
private fun directionToIndex(direction: String): Int {
    return when (direction) {
        "upLeft" -> 0
        "up" -> 1
        "upRight" -> 2
        "left" -> 3
        "center" -> 4
        "right" -> 5
        "downLeft" -> 6
        "down" -> 7
        "downRight" -> 8
        else -> 4 // 未知方向先放 center
    }
}