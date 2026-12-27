import sys
sys.path.append('.')
import gi
gi.require_version('Gst', '1.0')
from gi.repository import GLib, Gst
import pyds
import can

# اتصال به SocketCAN
bus = can.interface.Bus(channel='can0', bustype='socketcan')

def osd_sink_pad_buffer_probe(pad, info, u_data):
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break

            # استخراج مختصات برای CAN
            rect = obj_meta.rect_params
            x_c = int(rect.left + (rect.width / 2))
            y_c = int(rect.top + (rect.height / 2))
            w = int(rect.width)
            h = int(rect.height)
            
            can_data = [
                obj_meta.class_id,
                (x_c >> 8) & 0xFF, x_c & 0xFF,
                (y_c >> 8) & 0xFF, y_c & 0xFF,
                min(w // 4, 255),
                min(h // 4, 255),
                int(obj_meta.confidence * 100)
            ]
            
            try:
                msg = can.Message(arbitration_id=0x1A4, data=can_data, is_extended_id=False)
                bus.send(msg)
            except Exception:
                pass
                
            try: 
                l_obj = l_obj.next
            except StopIteration:
                break
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
            
    return Gst.PadProbeReturn.OK

def main(args):
    Gst.init(None)
    pipeline = Gst.Pipeline()

    # تنظیمات دوربین بر اساس فایل کانفیگ کاربر
    source = Gst.ElementFactory.make("v4l2src", "usb-cam-source")
    source.set_property('device', '/dev/video0') # node 0
    
    # فیلتر برای ست کردن رزولوشن و فریم‌ریت دوربین (همگام با کانفیگ)
    caps_v4l2src = Gst.ElementFactory.make("capsfilter", "v4l2src_caps")
    caps_v4l2src.set_property('caps', Gst.Caps.from_string("video/x-raw, width=640, height=480")) #
    
    vidconvsrc = Gst.ElementFactory.make("videoconvert", "convertor_src1")
    nvvidconvsrc = Gst.ElementFactory.make("nvvideoconvert", "convertor_src2")
    caps_vidconvsrc = Gst.ElementFactory.make("capsfilter", "nvmm_caps")
    caps_vidconvsrc.set_property('caps', Gst.Caps.from_string("video/x-raw(memory:NVMM)"))

    # تنظیمات Streammux (همگام با کانفیگ)
    streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
    streammux.set_property('live-source', 1) #[cite: 2]
    streammux.set_property('width', 1280) #[cite: 2]
    streammux.set_property('height', 720) #[cite: 2]
    streammux.set_property('batch-size', 1) #[cite: 2]
    streammux.set_property('batched-push-timeout', 40000) #[cite: 2]

    # تنظیمات YOLO (همگام با کانفیگ)
    pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
    pgie.set_property('config-file-path', "config_infer_primary_yoloV8.txt") #[cite: 2]

    # تنظیمات Tracker (همگام با کانفیگ)
    tracker = Gst.ElementFactory.make("nvtracker", "tracker")
    tracker.set_property('tracker-width', 960) #[cite: 2]
    tracker.set_property('tracker-height', 576) #[cite: 2]
    tracker.set_property('ll-lib-file', '/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so') #[cite: 2]
    tracker.set_property('ll-config-file', '/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml') #[cite: 2]
    tracker.set_property('display-tracking-id', 1) #[cite: 2]

    nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
    nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
    sink = Gst.ElementFactory.make("nv3dsink", "nvvideo-renderer") # Type=2 in sink0[cite: 2]
    sink.set_property('sync', 0) #[cite: 2]

    # اضافه کردن المان‌ها به پایپ‌لاین
    pipeline.add(source)
    pipeline.add(caps_v4l2src)
    pipeline.add(vidconvsrc)
    pipeline.add(nvvidconvsrc)
    pipeline.add(caps_vidconvsrc)
    pipeline.add(streammux)
    pipeline.add(pgie)
    pipeline.add(tracker)
    pipeline.add(nvvidconv)
    pipeline.add(nvosd)
    pipeline.add(sink)

    # لینک کردن المان‌ها
    source.link(caps_v4l2src)
    caps_v4l2src.link(vidconvsrc)
    vidconvsrc.link(nvvidconvsrc)
    nvvidconvsrc.link(caps_vidconvsrc)

    sinkpad = streammux.get_request_pad("sink_0")
    srcpad = caps_vidconvsrc.get_static_pad("src")
    srcpad.link(sinkpad)

    streammux.link(pgie)
    pgie.link(tracker)
    tracker.link(nvvidconv)
    nvvidconv.link(nvosd)
    nvosd.link(sink)

    # اتصال پروب به سینک پد OSD
    osdsinkpad = nvosd.get_static_pad("sink")
    osdsinkpad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except:
        pass
    pipeline.set_state(Gst.State.NULL)

if __name__ == '__main__':
    sys.exit(main(sys.argv))
