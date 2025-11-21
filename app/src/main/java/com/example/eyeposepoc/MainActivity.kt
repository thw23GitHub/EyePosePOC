package com.example.eyeposepoc

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.example.eyeposepoc.ui.theme.EyePosePOCTheme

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
    val processor = remember { EyePoseProcessor(context) }

    var bitmaps by remember { mutableStateOf<List<Bitmap>>(emptyList()) }
    var resultText by remember { mutableStateOf("请先选择图片（可多选，最多 9 张）") }
    var firstCropBitmap by remember { mutableStateOf<Bitmap?>(null) }

    // 多选图片
    val pickImagesLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetMultipleContents()
    ) { uris: List<Uri> ->
        firstCropBitmap = null
        if (uris.isEmpty()) {
            bitmaps = emptyList()
            resultText = "未选择图片"
            return@rememberLauncherForActivityResult
        }

        val newList = mutableListOf<Bitmap>()
        for (uri in uris.take(9)) {
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    val bmp = BitmapFactory.decodeStream(input)
                    if (bmp != null) newList.add(bmp)
                }
            } catch (_: Exception) {
            }
        }

        bitmaps = newList
        resultText = if (bitmaps.isNotEmpty()) {
            "已选择 ${bitmaps.size} 张图片，点击“识别眼位”开始识别"
        } else {
            "无法解析所选图片，请重试"
        }
    }

    Scaffold(
        topBar = { TopAppBar(title = { Text("Eye Pose POC") }) },
        bottomBar = {
            Surface(tonalElevation = 3.dp) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(12.dp),
                    horizontalArrangement = Arrangement.SpaceEvenly
                ) {
                    Button(
                        onClick = { pickImagesLauncher.launch("image/*") },
                        modifier = Modifier.weight(1f)
                    ) { Text("选择图片") }

                    Spacer(modifier = Modifier.width(12.dp))

                    Button(
                        onClick = {
                            if (bitmaps.isEmpty()) {
                                resultText = "请先选择至少 1 张图片"
                                return@Button
                            }

                            val sb = StringBuilder()
                            var firstCropPath: String? = null

                            bitmaps.forEachIndexed { index, bmp ->
                                val res = processor.analyze(bmp)

                                if (firstCropPath == null && res.croppedPath != null) {
                                    firstCropPath = res.croppedPath
                                }

                                sb.appendLine("【第 ${index + 1} 张】")
                                if (res.error != null) {
                                    sb.appendLine("识别失败/不可靠：${res.error}")
                                } else {
                                    sb.appendLine("成功检测到 ${res.landmarksCount} 个关键点")
                                    sb.appendLine("方向：${res.direction}")
                                    sb.appendLine(
                                        "dx = ${"%.3f".format(res.dx)}, " +
                                                "dy = ${"%.3f".format(res.dy)}"
                                    )
                                    sb.appendLine("置信度 = ${"%.2f".format(res.confidence)}")
                                    sb.appendLine("裁剪文件：${res.croppedPath ?: "未生成"}")
                                }
                                sb.appendLine()
                            }

                            resultText = sb.toString().trimEnd()

                            firstCropBitmap = firstCropPath?.let { path ->
                                try {
                                    BitmapFactory.decodeFile(path)
                                } catch (_: Exception) {
                                    null
                                }
                            }
                        },
                        modifier = Modifier.weight(1f)
                    ) { Text("识别眼位") }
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
            if (bitmaps.isNotEmpty()) {
                Text(
                    text = "当前仅预览第 1 张，共 ${bitmaps.size} 张",
                    style = MaterialTheme.typography.bodyMedium
                )
            } else {
                Text("尚未选择图片", style = MaterialTheme.typography.bodyMedium)
            }

            Spacer(modifier = Modifier.height(8.dp))

            // 2:1 裁剪预览卡片
            val cropBmp = firstCropBitmap
            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(2f),
                elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
            ) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center
                ) {
                    if (cropBmp != null) {
                        Image(
                            bitmap = cropBmp.asImageBitmap(),
                            contentDescription = "裁剪预览（第 1 张）",
                            modifier = Modifier.fillMaxSize()
                        )
                    } else {
                        Text("裁剪预览（第 1 张）将在识别后显示")
                    }
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            Text(
                text = "识别结果",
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