// Read-only capability probe for Hikrobot MV-CB060-10UC-S sync features.
// Does not modify repo sources. Modes:
//   --caps                open each camera, print trigger/line/exposure features
//   --readout SERIAL      single camera: trigger->frame latency at 15ms/1ms exposure
//   --freerun SERIAL      single camera: max free-run fps at 1840x1840, 15ms exposure
#include <MvCameraControl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

struct Cam {
    MV_CC_DEVICE_INFO raw{};
    std::string serial, model;
};

std::vector<Cam> enumerate() {
    MV_CC_DEVICE_INFO_LIST list{};
    int r = MV_CC_EnumDevices(MV_USB_DEVICE, &list);
    if (r != MV_OK) {
        std::printf("EnumDevices failed 0x%x\n", r);
        return {};
    }
    std::vector<Cam> out;
    for (unsigned i = 0; i < list.nDeviceNum && i < 16; ++i) {
        Cam c;
        c.raw = *list.pDeviceInfo[i];
        if (c.raw.nTLayerType == MV_USB_DEVICE) {
            auto& u = c.raw.SpecialInfo.stUsb3VInfo;
            c.serial = reinterpret_cast<char*>(u.chSerialNumber);
            c.model = reinterpret_cast<char*>(u.chModelName);
        }
        out.push_back(c);
    }
    return out;
}

void* openCam(const Cam& c) {
    void* h = nullptr;
    if (MV_CC_CreateHandle(&h, const_cast<MV_CC_DEVICE_INFO*>(&c.raw)) != MV_OK) return nullptr;
    if (MV_CC_OpenDevice(h, MV_ACCESS_Exclusive, 0) != MV_OK) {
        MV_CC_DestroyHandle(h);
        return nullptr;
    }
    return h;
}
void closeCam(void* h) {
    if (!h) return;
    MV_CC_CloseDevice(h);
    MV_CC_DestroyHandle(h);
}
bool setEnum(void* h, const char* k, unsigned v) {
    int r = MV_CC_SetEnumValue(h, k, v);
    if (r != MV_OK) std::printf("  SET %s=%u FAILED 0x%x\n", k, v, r);
    return r == MV_OK;
}
bool setFloat(void* h, const char* k, double v) { return MV_CC_SetFloatValue(h, k, static_cast<float>(v)) == MV_OK; }
bool setBool(void* h, const char* k, bool v) { return MV_CC_SetBoolValue(h, k, v) == MV_OK; }
bool setInt(void* h, const char* k, int64_t v) { return MV_CC_SetIntValueEx(h, k, v) == MV_OK; }

const char* enumName(const char* key, unsigned v) {
    if (!std::strcmp(key, "TriggerMode")) return v == 0 ? "Off" : (v == 1 ? "On" : "?");
    if (!std::strcmp(key, "TriggerSource")) {
        switch (v) {
            case 0: return "Line0"; case 1: return "Line1"; case 2: return "Line2";
            case 3: return "Line3"; case 4: return "Counter0"; case 5: return "Line4";
            case 6: return "EncoderModuleOut"; case 7: return "Software"; case 8: return "FrequencyConverter";
            case 9: return "CC1"; case 10: return "Action2"; case 11: return "CC2"; case 12: return "CC3";
            case 13: return "CC4"; case 14: return "Line5"; case 15: return "Line6"; case 16: return "Line7";
            case 17: return "Line8"; case 18: return "Line9"; case 19: return "Line10"; case 20: return "Line11";
            case 22: return "Action1"; case 23: return "Action3"; case 24: return "Action4"; case 25: return "Anyway";
            default: return "?";
        }
    }
    if (!std::strcmp(key, "TriggerActivation")) {
        switch (v) { case 0: return "RisingEdge"; case 1: return "FallingEdge"; case 2: return "LevelHigh"; case 3: return "LevelLow"; default: return "?"; }
    }
    if (!std::strcmp(key, "LineMode")) {
        switch (v) { case 0: return "Input"; case 1: return "Output"; default: return "?"; }
    }
    if (!std::strcmp(key, "LineSource")) return v == 0 ? "Off" : (v == 1 ? "Software" : (v == 3 ? "ExposureActive" : "?"));
    return "?";
}

void dumpEnum(void* h, const char* key) {
    MVCC_ENUMVALUE v{};
    int r = MV_CC_GetEnumValue(h, key, &v);
    if (r != MV_OK) { std::printf("  %-28s NOT AVAILABLE (0x%x)\n", key, r); return; }
    std::printf("  %-28s cur=%u supported[%u]=", key, v.nCurValue, v.nSupportedNum);
    for (unsigned i = 0; i < v.nSupportedNum && i < 64; ++i) {
        MVCC_ENUMENTRY entry{};
        entry.nValue = v.nSupportValue[i];
        const char* name = enumName(key, v.nSupportValue[i]);
        if (MV_CC_GetEnumEntrySymbolic(h, key, &entry) == MV_OK && entry.chSymbolic[0])
            name = entry.chSymbolic;
        std::printf("%u:%s ", v.nSupportValue[i], name);
    }
    std::printf("\n");
}
void dumpFloat(void* h, const char* key) {
    MVCC_FLOATVALUE v{};
    int r = MV_CC_GetFloatValue(h, key, &v);
    if (r != MV_OK) { std::printf("  %-28s NOT AVAILABLE (0x%x)\n", key, r); return; }
    std::printf("  %-28s cur=%.3f min=%.3f max=%.3f\n", key, v.fCurValue, v.fMin, v.fMax);
}
void dumpInt(void* h, const char* key) {
    MVCC_INTVALUE_EX v{};
    int r = MV_CC_GetIntValueEx(h, key, &v);
    if (r != MV_OK) { std::printf("  %-28s NOT AVAILABLE (0x%x)\n", key, r); return; }
    std::printf("  %-28s cur=%lld min=%lld max=%lld inc=%lld\n", key, (long long)v.nCurValue, (long long)v.nMin, (long long)v.nMax, (long long)v.nInc);
}

void apply1840(void* h) {
    setInt(h, "Width", 1840);
    setInt(h, "Height", 1840);
    setInt(h, "OffsetX", 616);
    setInt(h, "OffsetY", 104);
    setEnum(h, "PixelFormat", 0x01080009 /*BayerRG8*/);
    setEnum(h, "ExposureAuto", 0);
    setFloat(h, "ExposureTime", 15000.0);
    setEnum(h, "GainAuto", 0);
    setFloat(h, "Gain", 10.0);
    setBool(h, "AcquisitionFrameRateEnable", true);
    setFloat(h, "AcquisitionFrameRate", 10.0);
}

int caps() {
    auto cams = enumerate();
    std::printf("enum: %zu USB camera(s)\n", cams.size());
    for (auto& c : cams) {
        std::printf("\n=== %s  %s ===\n", c.serial.c_str(), c.model.c_str());
        void* h = openCam(c);
        if (!h) { std::printf("  OPEN FAILED\n"); continue; }
        std::printf("  DeviceTimestampTickFrequency: "); dumpInt(h, "DeviceTimestampTickFrequency");
        dumpEnum(h, "TriggerMode");
        dumpEnum(h, "TriggerSource");
        dumpEnum(h, "TriggerActivation");
        dumpFloat(h, "TriggerDelay");
        dumpFloat(h, "ExposureTime");
        dumpInt(h, "ExposureStartDelay");
        dumpFloat(h, "AcquisitionFrameRate");
        dumpInt(h, "AcquisitionFrameRateEnable");
        dumpFloat(h, "ResultingFrameRate");
        dumpInt(h, "Width"); dumpInt(h, "Height");
        dumpEnum(h, "LineSelector");
        MVCC_ENUMVALUE sel{};
        if (MV_CC_GetEnumValue(h, "LineSelector", &sel) == MV_OK) {
            for (unsigned i = 0; i < sel.nSupportedNum && i < 8; ++i) {
                if (!setEnum(h, "LineSelector", sel.nSupportValue[i])) continue;
                std::printf("  -- LineSelector=%u --\n", sel.nSupportValue[i]);
                dumpEnum(h, "LineMode");
                dumpEnum(h, "LineSource");
                dumpEnum(h, "LineInverter");
            }
        }
        // Test switching to software trigger and back.
        bool ok = setEnum(h, "TriggerMode", 1) && setEnum(h, "TriggerSource", 7);
        unsigned cur = 999;
        MVCC_ENUMVALUE tm{};
        if (MV_CC_GetEnumValue(h, "TriggerMode", &tm) == MV_OK) cur = tm.nCurValue;
        MVCC_ENUMVALUE ts{};
        unsigned src = 999;
        if (MV_CC_GetEnumValue(h, "TriggerSource", &ts) == MV_OK) src = ts.nCurValue;
        std::printf("  SW-TRIGGER SET TEST: accepted=%d TriggerMode=%u TriggerSource=%u\n", ok, cur, src);
        // Hardware-trigger source test: Line2, then Line5.
        for (unsigned line : {2u, 14u}) {
            setEnum(h, "TriggerMode", 1);
            int src_r = MV_CC_SetEnumValue(h, "TriggerSource", line);
            std::printf("  LINE-TRIGGER source=%u set_ret=0x%x\n", line, src_r);
            dumpEnum(h, "TriggerActivation");
            dumpFloat(h, "TriggerDelay");
            dumpInt(h, "TriggerFilterDuration");
        }
        setEnum(h, "TriggerSource", 7);
        setEnum(h, "TriggerMode", 0);
        closeCam(h);
    }
    return 0;
}

bool grabOne(void* h, MV_FRAME_OUT& out, int timeout_ms) {
    std::memset(&out, 0, sizeof(out));
    return MV_CC_GetImageBuffer(h, &out, timeout_ms) == MV_OK;
}

int readout(const std::string& serial) {
    auto cams = enumerate();
    const Cam* cam = nullptr;
    for (auto& c : cams) if (c.serial == serial) cam = &c;
    if (!cam) { std::printf("serial %s not found\n", serial.c_str()); return 2; }
    void* h = openCam(*cam);
    if (!h) { std::printf("open failed (busy?)\n"); return 3; }
    apply1840(h);
    setFloat(h, "AcquisitionFrameRate", 100000.0);
    setEnum(h, "TriggerMode", 1);
    setEnum(h, "TriggerSource", 7);
    setFloat(h, "TriggerDelay", 0.0);
    int r = MV_CC_StartGrabbing(h);
    if (r != MV_OK) { std::printf("StartGrabbing failed 0x%x\n", r); closeCam(h); return 4; }
    // flush any stale frames
    { MV_FRAME_OUT o; while (grabOne(h, o, 20)) MV_CC_FreeImageBuffer(h, &o); }
    for (double exp_us : {15000.0, 1000.0}) {
        setFloat(h, "ExposureTime", exp_us);
        sleep_ms(100);
        std::printf("EXPOSURE %.0f us\n", exp_us);
        for (int i = 0; i < 12; ++i) {
            int64_t t0 = now_ns();
            int tr = MV_CC_SetCommandValue(h, "TriggerSoftware");
            int64_t t1 = now_ns();
            MV_FRAME_OUT out;
            bool ok = grabOne(h, out, 3000);
            int64_t t2 = now_ns();
            if (!ok) { std::printf("  round=%d trigger=0x%x grab=timeout\n", i, tr); continue; }
            const auto& info = out.stFrameInfo;
            uint64_t ticks = ((uint64_t)info.nDevTimeStampHigh << 32) | info.nDevTimeStampLow;
            std::printf("  round=%d trigger_ret=0x%x cmd_us=%.3f total_us=%.3f fExposure=%.0f frame=%ux%u bytes=%u devticks=%llu\n",
                        i, tr, (t1 - t0) / 1e3, (t2 - t0) / 1e3, info.fExposureTime,
                        info.nExtendWidth ? info.nExtendWidth : info.nWidth,
                        info.nExtendHeight ? info.nExtendHeight : info.nHeight,
                        info.nFrameLen, (unsigned long long)ticks);
            MV_CC_FreeImageBuffer(h, &out);
        }
    }
    MV_CC_StopGrabbing(h);
    setEnum(h, "TriggerMode", 0);
    closeCam(h);
    return 0;
}

int freerun(const std::string& serial) {
    auto cams = enumerate();
    const Cam* cam = nullptr;
    for (auto& c : cams) if (c.serial == serial) cam = &c;
    if (!cam) { std::printf("serial %s not found\n", serial.c_str()); return 2; }
    void* h = openCam(*cam);
    if (!h) { std::printf("open failed (busy?)\n"); return 3; }
    apply1840(h);
    setBool(h, "AcquisitionFrameRateEnable", false);
    setEnum(h, "TriggerMode", 0);
    setFloat(h, "ExposureTime", 15000.0);
    if (MV_CC_StartGrabbing(h) != MV_OK) { std::printf("StartGrabbing failed\n"); closeCam(h); return 4; }
    { MV_FRAME_OUT o; while (grabOne(h, o, 20)) MV_CC_FreeImageBuffer(h, &o); }
    int64_t begin = now_ns();
    int count = 0;
    std::vector<double> intervals;
    int64_t last_ticks = -1;
    while (now_ns() - begin < 4'000'000'000LL) {
        MV_FRAME_OUT out;
        if (!grabOne(h, out, 1000)) continue;
        ++count;
        uint64_t ticks = ((uint64_t)out.stFrameInfo.nDevTimeStampHigh << 32) | out.stFrameInfo.nDevTimeStampLow;
        if (last_ticks >= 0) intervals.push_back((double)(ticks - (uint64_t)last_ticks) / 1.0e8 * 1e3);
        last_ticks = (int64_t)ticks;
        MV_CC_FreeImageBuffer(h, &out);
    }
    double secs = (now_ns() - begin) / 1e9;
    std::printf("FREERUN max: frames=%d in %.2fs fps=%.3f", count, secs, count / secs);
    if (!intervals.empty()) {
        std::sort(intervals.begin(), intervals.end());
        std::printf(" tick_interval_ms p50=%.3f p95=%.3f min=%.3f max=%.3f (assume 1e8 ticks/s)", intervals[intervals.size()/2], intervals[(size_t)(intervals.size()*0.95)], intervals.front(), intervals.back());
    }
    std::printf("\n");
    MV_CC_StopGrabbing(h);
    closeCam(h);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "--caps";
    if (mode == "--caps") return caps();
    if (mode == "--readout") return readout(argc > 2 ? argv[2] : "DB3391027");
    if (mode == "--freerun") return freerun(argc > 2 ? argv[2] : "DB3391027");
    std::printf("unknown mode\n");
    return 1;
}
