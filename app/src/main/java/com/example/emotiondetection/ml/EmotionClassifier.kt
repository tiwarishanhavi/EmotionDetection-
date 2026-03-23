package com.example.emotiondetection.ml
import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
class EmotionClassifier(private val context: Context) {
    companion object {
        private const val TAG = "EmotionClassifier"
        private const val MODEL_FILE = "emotion_model.tflite"
        private const val INPUT_WIDTH = 64
        private const val INPUT_HEIGHT = 64
        private const val INPUT_CHANNELS = 1
        private const val NUM_CLASSES = 7
        val EMOTION_LABELS = arrayOf(
            "Angry",
            "Disgust", 
            "Fear",
            "Happy",
            "Sad",
            "Surprise",
            "Neutral"
        )
        val EMOTION_EMOJIS = arrayOf(
            "😡",  
            "🤢",  
            "😨",  
            "😄",  
            "😢",  
            "😲",  
            "😐"   
        )
    }
    private var interpreter: Interpreter? = null
    private lateinit var inputBuffer: ByteBuffer
    private lateinit var outputBuffer: Array<FloatArray>
    private var isInitialized = false
    data class EmotionResult(
        val emotion: String,      
        val emoji: String,        
        val confidence: Float,    
        val allProbabilities: FloatArray  
    )
    fun initialize(): Boolean {
        try {
            val modelBuffer = loadModelFile()
            if (modelBuffer == null) {
                Log.e(TAG, "Failed to load model file")
                return false
            }
            val options = Interpreter.Options()
            options.setNumThreads(4)  
            interpreter = Interpreter(modelBuffer, options)
            val inputSize = 1 * INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNELS * 4
            inputBuffer = ByteBuffer.allocateDirect(inputSize)
            inputBuffer.order(ByteOrder.nativeOrder())
            outputBuffer = Array(1) { FloatArray(NUM_CLASSES) }
            isInitialized = true
            Log.d(TAG, "Emotion classifier initialized successfully")
            logModelInfo()
            return true
        } catch (e: Exception) {
            Log.e(TAG, "Error initializing emotion classifier", e)
            return false
        }
    }
    private fun loadModelFile(): MappedByteBuffer? {
        return try {
            val assetFileDescriptor = context.assets.openFd(MODEL_FILE)
            val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
            val fileChannel = inputStream.channel
            val startOffset = assetFileDescriptor.startOffset
            val declaredLength = assetFileDescriptor.declaredLength
            val modelBuffer = fileChannel.map(
                FileChannel.MapMode.READ_ONLY, 
                startOffset, 
                declaredLength
            )
            Log.d(TAG, "Model loaded: ${declaredLength / 1024} KB")
            modelBuffer
        } catch (e: Exception) {
            Log.e(TAG, "Error loading model file: $MODEL_FILE", e)
            null
        }
    }
    private fun logModelInfo() {
        interpreter?.let { interp ->
            val inputTensor = interp.getInputTensor(0)
            val outputTensor = interp.getOutputTensor(0)
            Log.d(TAG, "Model Input: shape=${inputTensor.shape().contentToString()}, " +
                "dtype=${inputTensor.dataType()}")
            Log.d(TAG, "Model Output: shape=${outputTensor.shape().contentToString()}, " +
                "dtype=${outputTensor.dataType()}")
        }
    }
    fun classify(faceData: FloatArray): EmotionResult? {
        if (!isInitialized || interpreter == null) {
            Log.w(TAG, "Classifier not initialized")
            return null
        }
        val expectedSize = INPUT_HEIGHT * INPUT_WIDTH * INPUT_CHANNELS
        if (faceData.size != expectedSize) {
            Log.e(TAG, "Invalid input size: ${faceData.size}, expected: $expectedSize")
            return null
        }
        try {
            inputBuffer.rewind()
            for (value in faceData) {
                inputBuffer.putFloat(value)
            }
            inputBuffer.rewind()
            interpreter?.run(inputBuffer, outputBuffer)
            val probabilities = outputBuffer[0]
            var maxIndex = 0
            var maxProb = probabilities[0]
            for (i in 1 until probabilities.size) {
                if (probabilities[i] > maxProb) {
                    maxProb = probabilities[i]
                    maxIndex = i
                }
            }
            val result = EmotionResult(
                emotion = EMOTION_LABELS[maxIndex],
                emoji = EMOTION_EMOJIS[maxIndex],
                confidence = maxProb * 100f,  
                allProbabilities = probabilities.clone()
            )
            Log.d(TAG, "Prediction: ${result.emotion} (${result.confidence.toInt()}%)")
            return result
        } catch (e: Exception) {
            Log.e(TAG, "Error during classification", e)
            return null
        }
    }
    fun isReady(): Boolean = isInitialized && interpreter != null
    fun release() {
        interpreter?.close()
        interpreter = null
        isInitialized = false
        Log.d(TAG, "Emotion classifier resources released")
    }
}
