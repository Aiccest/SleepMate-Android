# Preserve Firebase component registrar no-arg constructors used by ML Kit reflection.
-keep class * implements com.google.firebase.components.ComponentRegistrar { public <init>(); }

# ONNX Runtime Java/JNI bridge used only by the isolated YuNet experiment.
-keep class ai.onnxruntime.** { *; }
