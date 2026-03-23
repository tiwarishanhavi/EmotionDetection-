package com.example.emotiondetection
import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.ImageProxy
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.example.emotiondetection.camera.CameraManager
import com.example.emotiondetection.ml.EmotionClassifier
import com.example.emotiondetection.opencv.FaceDetector
import com.example.emotiondetection.ui.FaceOverlayView
import com.example.emotiondetection.utils.ImageUtils
import org.opencv.android.OpenCVLoader
import org.opencv.core.Mat
import org.opencv.core.Rect
class MainActivity : AppCompatActivity() {
    companion object {
        private const val TAG = "MainActivity"
    }
    private lateinit var previewView: PreviewView
    private lateinit var faceOverlayView: FaceOverlayView
    private lateinit var emotionText: TextView
    private lateinit var emojiText: TextView
    private lateinit var confidenceText: TextView
    private lateinit var statusText: TextView
    private lateinit var cameraManager: CameraManager
    private lateinit var faceDetector: FaceDetector
    private lateinit var emotionClassifier: EmotionClassifier
    private var isOpenCVInitialized = false
    private var isClassifierInitialized = false
    private var frameCount = 0L
    private var currentFaceRect: Rect? = null
    private var lastEmotionResult: EmotionClassifier.EmotionResult? = null
    @Volatile
    private var isProcessingFrame = false
    private var lastUIUpdateTime = 0L
    private val UI_UPDATE_INTERVAL_MS = 50L
    private val emotionHistory = mutableListOf<Pair<String, Float>>() 
    private val EMOTION_HISTORY_SIZE = 5  
    private val MIN_CONFIDENCE_THRESHOLD = 15f
    private val MIN_HISTORY_CONFIDENCE = 10f
    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted: Boolean ->
        if (isGranted) {
            Log.d(TAG, "Camera permission granted")
            startCamera()
        } else {
            Log.e(TAG, "Camera permission denied")
            Toast.makeText(
                this,
                "Camera permission is required for this app",
                Toast.LENGTH_LONG
            ).show()
            finish()
        }
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        initializeViews()
        initializeOpenCV()
        initializeFaceDetector()
        initializeEmotionClassifier()
        cameraManager = CameraManager(
            context = this,
            previewView = previewView,
            lifecycleOwner = this
        )
        checkCameraPermission()
    }
    private fun initializeViews() {
        previewView = findViewById(R.id.previewView)
        faceOverlayView = findViewById(R.id.faceOverlayView)
        emotionText = findViewById(R.id.emotionText)
        emojiText = findViewById(R.id.emojiText)
        confidenceText = findViewById(R.id.confidenceText)
        statusText = findViewById(R.id.statusText)
    }
    private fun initializeOpenCV() {
        isOpenCVInitialized = OpenCVLoader.initDebug()
        if (isOpenCVInitialized) {
            Log.d(TAG, "OpenCV initialized successfully")
        } else {
            Log.e(TAG, "OpenCV initialization FAILED")
            Toast.makeText(
                this,
                "OpenCV failed to initialize. App may not work correctly.",
                Toast.LENGTH_LONG
            ).show()
        }
    }
    private fun initializeFaceDetector() {
        if (!isOpenCVInitialized) {
            Log.e(TAG, "Cannot initialize FaceDetector - OpenCV not ready")
            showErrorMessage(
                "OpenCV not available",
                "Face detection requires OpenCV. Please restart the app."
            )
            return
        }
        try {
            faceDetector = FaceDetector(this)
            val success = faceDetector.initialize()
            if (success) {
                Log.d(TAG, "FaceDetector initialized successfully")
            } else {
                Log.e(TAG, "FaceDetector initialization FAILED")
                showErrorMessage(
                    "Face Detection Error",
                    "Could not load face detection model. Check that haarcascade_frontalface_default.xml is in assets folder."
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Exception initializing FaceDetector", e)
            showErrorMessage(
                "Face Detection Error",
                "Unexpected error: ${e.message}"
            )
        }
    }
    private fun initializeEmotionClassifier() {
        try {
            emotionClassifier = EmotionClassifier(this)
            isClassifierInitialized = emotionClassifier.initialize()
            if (isClassifierInitialized) {
                Log.d(TAG, "EmotionClassifier initialized successfully")
            } else {
                Log.e(TAG, "EmotionClassifier initialization FAILED")
                showErrorMessage(
                    "Model Load Error",
                    "Could not load emotion_model.tflite. Please ensure the model file is in the assets folder."
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Exception initializing EmotionClassifier", e)
            isClassifierInitialized = false
            showErrorMessage(
                "Model Load Error",
                "Unexpected error loading model: ${e.message}"
            )
        }
    }
    private fun checkCameraPermission() {
        when {
            ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED -> {
                Log.d(TAG, "Camera permission already granted")
                startCamera()
            }
            else -> {
                Log.d(TAG, "Requesting camera permission")
                cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
            }
        }
    }
    private fun startCamera() {
        runOnUiThread {
            statusText.text = "Initializing camera..."
        }
        cameraManager.startCamera { imageProxy ->
            processFrame(imageProxy)
        }
        runOnUiThread {
            statusText.text = "Camera ready - Looking for face..."
        }
    }
    private fun processFrame(imageProxy: ImageProxy) {
        if (isProcessingFrame) {
            imageProxy.close()
            return
        }
        isProcessingFrame = true
        var rgbaMat: Mat? = null
        var rotatedMat: Mat? = null
        var mirroredMat: Mat? = null
        try {
            if (!isOpenCVInitialized) {
                Log.w(TAG, "Skipping frame - OpenCV not initialized")
                return
            }
            frameCount++
            rgbaMat = ImageUtils.imageProxyToMat(imageProxy)
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            rotatedMat = ImageUtils.rotateMat(rgbaMat, rotationDegrees)
            mirroredMat = ImageUtils.flipMatHorizontal(rotatedMat)
            if (frameCount % 30 == 0L) {
                Log.d(TAG, "Frame #$frameCount: " +
                    "original=${rgbaMat.cols()}x${rgbaMat.rows()}, " +
                    "rotation=$rotationDegrees°, " +
                    "processed=${mirroredMat.cols()}x${mirroredMat.rows()}")
            }
            val faceRect = faceDetector.detectLargestFace(mirroredMat)
            currentFaceRect = faceRect
            if (faceRect != null) {
                if (frameCount % 30 == 0L) {
                    Log.d(TAG, "Face detected at: x=${faceRect.x}, y=${faceRect.y}, " +
                        "w=${faceRect.width}, h=${faceRect.height}")
                }
                val imageWidth = mirroredMat.cols()
                val imageHeight = mirroredMat.rows()
                runOnUiThread {
                    faceOverlayView.setImageDimensions(imageWidth, imageHeight)
                    faceOverlayView.setFaceRect(faceRect)
                }
                val faceData = ImageUtils.preprocessFaceForModel(mirroredMat, faceRect)
                if (faceData != null && isClassifierInitialized) {
                    val result = emotionClassifier.classify(faceData)
                    if (result != null) {
                        lastEmotionResult = result
                        val currentTime = System.currentTimeMillis()
                        if (currentTime - lastUIUpdateTime >= UI_UPDATE_INTERVAL_MS) {
                            lastUIUpdateTime = currentTime
                            val smoothedResult = applyEmotionSmoothing(result)
                            runOnUiThread {
                                updateEmotionUI(smoothedResult)
                            }
                        }
                    }
                } else {
                    runOnUiThread {
                        statusText.text = "Processing face..."
                    }
                }
            } else {
                currentFaceRect = null
                runOnUiThread {
                    faceOverlayView.clearFaceRect()
                    statusText.text = "Looking for face..."
                    emotionText.text = "--"
                    emojiText.text = "🔍"
                    confidenceText.text = "Confidence: --"
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error processing frame: ${e.message}", e)
        } finally {
            ImageUtils.releaseMats(
                rgbaMat,
                if (rotatedMat !== rgbaMat) rotatedMat else null,
                if (mirroredMat !== rotatedMat) mirroredMat else null
            )
            imageProxy.close()
            isProcessingFrame = false
        }
    }
    private fun applyEmotionSmoothing(
        currentResult: EmotionClassifier.EmotionResult
    ): EmotionClassifier.EmotionResult {
        if (currentResult.confidence >= MIN_HISTORY_CONFIDENCE) {
            emotionHistory.add(Pair(currentResult.emotion, currentResult.confidence))
        }
        while (emotionHistory.size > EMOTION_HISTORY_SIZE) {
            emotionHistory.removeAt(0)
        }
        if (emotionHistory.isEmpty()) {
            return currentResult
        }
        val weightedScores = mutableMapOf<String, Float>()
        for ((emotion, confidence) in emotionHistory) {
            val currentScore = weightedScores.getOrDefault(emotion, 0f)
            weightedScores[emotion] = currentScore + (confidence * confidence / 100f)
        }
        val bestEmotion = weightedScores.maxByOrNull { it.value }?.key ?: currentResult.emotion
        val emotionConfidences = emotionHistory
            .filter { it.first == bestEmotion }
            .map { it.second }
        val smoothedConfidence = if (emotionConfidences.isNotEmpty()) {
            emotionConfidences.average().toFloat()
        } else {
            currentResult.confidence
        }
        if (smoothedConfidence < MIN_CONFIDENCE_THRESHOLD) {
            return EmotionClassifier.EmotionResult(
                emotion = "Uncertain",
                emoji = "🤔",
                confidence = smoothedConfidence,
                allProbabilities = currentResult.allProbabilities
            )
        }
        val emotionIndex = EmotionClassifier.EMOTION_LABELS.indexOf(bestEmotion)
        return if (emotionIndex >= 0) {
            EmotionClassifier.EmotionResult(
                emotion = bestEmotion,
                emoji = EmotionClassifier.EMOTION_EMOJIS[emotionIndex],
                confidence = smoothedConfidence,
                allProbabilities = currentResult.allProbabilities
            )
        } else {
            currentResult
        }
    }
    private fun updateEmotionUI(result: EmotionClassifier.EmotionResult) {
        try {
            emotionText.text = result.emotion
            emojiText.text = result.emoji
            confidenceText.text = "Confidence: ${result.confidence.toInt()}%"
            statusText.text = "Face detected!"
        } catch (e: Exception) {
            Log.e(TAG, "Error updating UI", e)
        }
    }
    private fun showErrorMessage(title: String, message: String) {
        runOnUiThread {
            Toast.makeText(this, "$title: $message", Toast.LENGTH_LONG).show()
            statusText.text = "Error: $title"
            emotionText.text = "--"
            emojiText.text = "⚠️"
            confidenceText.text = message
        }
    }
    private fun isSystemReady(): Boolean {
        return isOpenCVInitialized && 
               ::faceDetector.isInitialized && faceDetector.isReady() &&
               isClassifierInitialized && ::emotionClassifier.isInitialized
    }
    override fun onDestroy() {
        super.onDestroy()
        cameraManager.shutdown()
        if (::faceDetector.isInitialized) {
            faceDetector.release()
        }
        if (::emotionClassifier.isInitialized) {
            emotionClassifier.release()
        }
        Log.d(TAG, "All resources released")
    }
}
