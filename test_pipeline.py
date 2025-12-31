import os
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '1'
# Mac 카메라권한 문제 관해 환경변수 추가 (Window 주석처리)

import cv2
import torch
import numpy as np
import time
import threading
import queue
import pyttsx3
import json
import os
from ultralytics import YOLO

# Whisper 음성인식 (더 정확함)
WHISPER_AVAILABLE = False
PYAUDIO_AVAILABLE = False
try:
    import whisper
    import pyaudio
    WHISPER_AVAILABLE = True
    PYAUDIO_AVAILABLE = True
except ImportError:
    pass

# ==========================================
# Optimized MVP Test Pipeline: TTS (음성 안내) 버전
# ==========================================

class MVPTestPipeline:
    def __init__(self):
        print("음성 지원 모드로 전환 중... 모델 로딩 중...")
        
        # 설정값
        self.inference_size = (320, 320)
        self.frame_skip = 3
        self.frame_count = 0
        self.K_DEPTH = 3000.0 
        self.running = False  # 제어용 플래그

        # 음성 안내 설정 (볼륨 및 뮤트)
        self.volume = 100  # 0 ~ 100
        self.is_muted = False

        # TTS 큐 및 스레드 초기화
        self.speech_queue = queue.Queue()
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

        # Whisper
        self.stt_thread = None
        if WHISPER_AVAILABLE and PYAUDIO_AVAILABLE:
            try:
                print("Whisper 모델 로딩 중...")
                # self.whisper_model = whisper.load_model("base")
                # self.whisper_model = whisper.load_model("small")
                self.whisper_model = whisper.load_model("tiny")
                self.stt_thread = threading.Thread(target=self._stt_worker, daemon=True)
                self.stt_thread.start()
            except Exception as e:
                print(f"STT 초기화 중 오류 발생: {e}")
        else:
            print("음성 명령이 비활성화되었습니다. (원인: whisper/pyaudio 미설치)")
        
        # 시작 알림 (스피커 확인용)
        self.speak("시스템을 시작합니다.")

        # 음성 상태 관리
        self.announced_objects = {} # {label: last_seen_time}
        self.announce_timeout = 8.0 # 8초 동안 안 보이면 안내 목록에서 삭제 (다시 나타나면 말함)

        # 모델 로딩
        self.yolo_model = YOLO('yolov8n.pt') 
        self.depth_model_type = "MiDaS_small"
        self.midas = torch.hub.load("intel-isl/MiDaS", self.depth_model_type, trust_repo=True)
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.midas.to(self.device).eval()
        
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        self.transform = midas_transforms.small_transform if self.depth_model_type == "MiDaS_small" else midas_transforms.dpt_transform

        self.last_objects = []
        self.last_depth_map = None
        self.last_depth_viz = None
        
        # 웹 스트리밍용 버퍼
        self.last_web_frame = None
        self.frame_lock = threading.Lock()

        # 한국어 클래스 맵
        self.class_names_ko = {
            'person': '사람', 'bicycle': '자전거', 'car': '자동차', 'motorcycle': '오토바이',
            'bus': '버스', 'truck': '트럭', 'traffic light': '신호등', 'stop sign': '정지 표지판',
            'bench': '벤치', 'dog': '개', 'cat': '고양이', 'backpack': '배낭', 'umbrella': '우산',
            'handbag': '핸드백', 'tie': '넥타이', 'suitcase': '여행가방', 'sports ball': '공',
            'bottle': '병', 'wine glass': '와인잔', 'cup': '컵', 'fork': '포크', 'knife': '칼',
            'spoon': '숟가락', 'bowl': '그릇', 'banana': '바나나', 'apple': '사과', 'sandwich': '샌드위치',
            'orange': '오렌지', 'broccoli': '브로콜리', 'carrot': '당근', 'hot dog': '핫도그', 'pizza': '피자',
            'donut': '도넛', 'cake': '케이크', 'chair': '의자', 'couch': '소파', 'potted plant': '화분',
            'bed': '침대', 'dining table': '식탁', 'toilet': '변기', 'tv': 'TV', 'laptop': '노트북',
            'mouse': '마우스', 'remote': '리모컨', 'keyboard': '키보드', 'cell phone': '핸드폰',
            'microwave': '전자레인지', 'oven': '오븐', '토스터': '토스터', 'sink': '싱크대',
            'refrigerator': '냉장고', 'book': '책', 'clock': '시계', 'vase': '꽃병', 'scissors': '가위',
            'teddy bear': '곰인형', 'hair drier': '헤어드라이어', 'toothbrush': '칫솔'
        }

    def _tts_worker(self):
        """별도 스레드에서 pyttsx3 엔진을 초기화하고 안내를 처리 (Cross-platform)"""
        # Windows용 pyttsx3 (주석해제)
        # try:
        #     engine = pyttsx3.init()
        #     engine.setProperty('rate', 150)
        # except Exception as e:
        #     print(f"[TTS 초기화 오류] {e}")
        #     return

        # MacOS용 say 명령어로 변경 (2줄 주석처리 해야함)
        import subprocess
        import platform

        while True:
            item = self.speech_queue.get()
            if item is None: break

            text, force_stop = item

            # 뮤트 상태면 무시 (단, 강제 종료 안내는 예외)
            if self.is_muted and not force_stop:
                self.speech_queue.task_done()
                continue

            # Window용 pyttsx3 (주석해제)
            # // 실시간 볼륨 적용 (pyttsx3는 0.0 ~ 1.0)                                                  
            # try:                                                                                      
                # engine.setProperty('volume', self.volume / 100.0)                                     
            # except:                                                                                   
                # pass                                                                                                                                                                                        
            # // force_stop 로직: pyttsx3는 말하기 도중 중단이 까다로울 수 있음.                         
            # // stop()을 호출하면 현재 말하는 것이 중단됨.                                              
            # if force_stop:                                                                            
               # if engine.isBusy():                                                                   
                  # engine.stop()

            print(f"[TTS 발화 시작] {text} (강제종료: {force_stop})")
            try:
                # Windows: pyttsx3 사용 (주석해제)
                # engine.say(text)
                # engine.runAndWait()

                # Mac: say 명령어 사용 (스레드에서도 동작)
                if platform.system() == 'Darwin':
                    subprocess.run(['say', '-r', '180', text])
                
            except Exception as e:
                print(f"[TTS 오류] {e}")
            print(f"[TTS 발화 완료] {text}")
            self.speech_queue.task_done()

    def _stt_worker(self):
        """마이크 소리를 듣고 명령어를 인식하는 스레드"""
        # Whisper
        import tempfile
        import wave

        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1024)

        print("음성 인식 준비 완료. 명령을 기다립니다...")

        while True:
            # 3초간 녹음
            frames = []
            for _ in range(0, int(16000 / 1024 * 3)):
                data = stream.read(1024, exception_on_overflow=False)
                frames.append(data)

            # 임시 파일로 저장
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wf = wave.open(f.name, 'wb')
                wf.setnchannels(1)
                wf.setsampwidth(p.get_sample_size(pyaudio.paInt16))
                wf.setframerate(16000)
                wf.writeframes(b''.join(frames))
                wf.close()

                # Whisper로 인식
                # fp16=False: CPU에서 FP16 미지원 경고 제거
                result = self.whisper_model.transcribe(f.name, language="ko", fp16=False)
                text = result["text"].replace(" ", "")

                os.unlink(f.name)

            if not text:
                continue

            print(f"음성 인식 결과: {text}")
            self.handle_command(text)

    def handle_command(self, text):
        """음성 인식을 통해 들어온 텍스트를 분석하여 명령 수행"""
        # 명령어 판별 (공백 제거 후 비교)
        text = text.replace(" ", "")
        
        if "종료" in text:
            self.speak("시스템을 종료합니다.", force_stop=True)
            self.running = False
        elif "다시시작" in text or "다시실행" in text:
            self.speak("시스템을 다시 시작합니다.", force_stop=True)
        elif "볼륨올려" in text:
            self.volume = min(100, self.volume + 20)
            self.speak(f"볼륨을 올렸습니다. 현재 볼륨 {self.volume}")
        elif "볼륨내려" in text:
            self.volume = max(0, self.volume - 20)
            self.speak(f"볼륨을 내렸습니다. 현재 볼륨 {self.volume}")
        elif "조용히해" in text or "정지해" in text:
            self.is_muted = True
            self.speak("음성 안내를 일시 정지합니다.", force_stop=True)
        elif "말해줘" in text or "다시말해" in text:
            self.is_muted = False
            self.speak("음성 안내를 다시 시작합니다.")

    def speak(self, text, force_stop=False):
        """안내 문구를 큐에 추가 (비동기)"""
        if force_stop:
            # 기존 큐에 쌓인 모든 메시지 무시하도록 큐 비우기 시도
            while not self.speech_queue.empty():
                try:
                    self.speech_queue.get_nowait()
                    self.speech_queue.task_done()
                except:
                    break
        self.speech_queue.put((text, force_stop))

    def stage2_yolo_optimized(self, frame):
        results = self.yolo_model(frame, imgsz=320, verbose=False) 
        objects = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                b = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                model_label = self.yolo_model.names[cls_id]
                ko_label = self.class_names_ko.get(model_label, model_label)
                objects.append({'box': b, 'label': ko_label})
        return objects

    def stage3_depth_optimized(self, frame):
        small_frame = cv2.resize(frame, (256, 256)) 
        img = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img).to(self.device)

        with torch.no_grad():
            prediction = self.midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy()
        depth_min, depth_max = depth_map.min(), depth_map.max()
        depth_norm = (255 * (depth_map - depth_min) / (depth_max - depth_min + 1e-5)).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
        
        return depth_map, depth_color

    def raw_to_meters(self, raw_val):
        if raw_val <= 0: return float('inf')
        meters = self.K_DEPTH / (raw_val + 1e-5)
        return meters
    
    # - Window는 cv2 사용 가능
    # def run(self):
    def run(self, headless=False):
        # headless=True: 창 안 띄움 (웹 서버용)
        # headless=False: 창 띄움 (직접 실행용)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("카메라를 열 수 없습니다.")
            return
        window_name_main = "MVP Test - Color (YOLO)"
        window_name_depth = "MVP Test - Depth (MiDaS)"
        # - Window는 cv2 사용 가능 (주석해제)
        # cv2.namedWindow(window_name_main)
        # cv2.namedWindow(window_name_depth)

        # - Mac에서 스레드 내 cv2 창 생성 불가로 headless 모드 추가
        if not headless:
            cv2.namedWindow(window_name_main)
            cv2.namedWindow(window_name_depth)

        print("\n=== 음성 안내(TTS)가 최적화된 MVP 파이프라인 시작 ===")
        
        # 시작 시 안내 음성 추가 (웹에서 다시 시작할 때도 나옴)
        self.speak("보조 시스템 안내를 시작합니다.", force_stop=True)

        self.running = True
        last_log_time = 0
        log_interval = 6.0 

        while self.running:
            ret, frame = cap.read()
            if not ret: break
            
            self.frame_count += 1
            current_time = time.time()
            
            # --- 파이프라인 연산 ---
            if self.frame_count % self.frame_skip == 1 or self.last_depth_map is None:
                self.last_objects = self.stage2_yolo_optimized(frame)
                self.last_depth_map, self.last_depth_viz = self.stage3_depth_optimized(frame)
            
            display_frame = frame.copy()
            should_log = (current_time - last_log_time) >= log_interval

            # 현재 프레임에서 발견된 사물 목록
            current_labels = set()

            for obj in self.last_objects:
                b = obj['box']
                label_name = obj['label']
                current_labels.add(label_name)
                
                cv2.rectangle(display_frame, (b[0], b[1]), (b[2], b[3]), (255, 255, 0), 2)
                
                cx = (b[0] + b[2]) // 2
                cy = int(b[3] * 0.9)
                h, w = self.last_depth_map.shape
                cx, cy = max(0, min(cx, w-1)), max(0, min(cy, h-1))
                
                raw_val = self.last_depth_map[cy, cx]
                meters = self.raw_to_meters(raw_val)
                
                display_label = f"{label_name}: {meters:.1f}m"
                cv2.putText(display_frame, display_label, (b[0], b[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                third = frame.shape[1] // 3
                direction = "좌측" if cx < third else "중앙" if cx < 2*third else "우측"

                # --- 음성 안내 로직 (한 번만 말하기) ---
                if meters < 10.0:
                    if label_name not in self.announced_objects:
                        self.speak(f"{direction}에 {label_name}가 있습니다. 거리는 {meters:.1f} 미터입니다.")
                        self.announced_objects[label_name] = current_time

                # 콘솔 출력 (6초마다만 상세 정보 출력)
                if should_log:
                    print(f"[거리 감지] {direction} | {label_name} | {meters:.2f}m")
                    print(f"[알림] {direction} | 사물: {label_name} | 거리: {meters:.1f}m")

            # 안내 상태 업데이트 (오랫동안 안 보인 사물은 목록에서 제거하여 재안내 가능하게 함)
            for label in list(self.announced_objects.keys()):
                if label not in current_labels:
                    if current_time - self.announced_objects[label] > self.announce_timeout:
                        del self.announced_objects[label]

            if should_log:
                last_log_time = current_time

            # 웹 스트리밍용으로 현재 프레임 저장
            with self.frame_lock:
                self.last_web_frame = display_frame.copy()

            # Window cv2 사용가능 (주석해제)
            # cv2.imshow(window_name_main, display_frame)
            # if self.last_depth_viz is not None:
            #     cv2.imshow(window_name_depth, self.last_depth_viz)
            # key = cv2.waitKey(1) & 0xFF
            # if key == ord('q') or key == 27:
            #     break
            # if cv2.getWindowProperty(window_name_main, cv2.WND_PROP_VISIBLE) < 1:
            #     break

            # Mac에서 스레드 내 cv2 창 표시 불가로 headless 모드 분기
            if not headless:
                cv2.imshow(window_name_main, display_frame)
                if self.last_depth_viz is not None:
                    cv2.imshow(window_name_depth, self.last_depth_viz)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                if cv2.getWindowProperty(window_name_main, cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                time.sleep(0.01)

        cap.release()
        # Window cv2 사용가능 (주석해제)
        # cv2.destroyAllWindows()

        # Mac에서 스레드 내 cv2 창 표시 불가로 headless
        if not headless:
            cv2.destroyAllWindows()

if __name__ == "__main__":
    pipeline = MVPTestPipeline()
    pipeline.run()
