# Preserve Firebase component registrar no-arg constructors used by ML Kit reflection.
-keep class * implements com.google.firebase.components.ComponentRegistrar { public <init>(); }

# Preserve the JNI entry point for the isolated native YuNet experiment.
-keep class com.sleepmate.app.YuNetNative { *; }
