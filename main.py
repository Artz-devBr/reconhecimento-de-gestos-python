import math
import time
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


class InteractionEngine:
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        self.last_actions = []
        self.running = False
        self.frame_count = 0
        self.model_path = Path(__file__).resolve().parent / 'holistic_landmarker.task'
        self.landmarker = self.create_landmarker()
        self.action_handlers = {
            'Mão aberta detectada': self.action_open_hand,
            'Punho fechado detectado': self.action_closed_fist,
            'Indicador apontando': self.action_pointing_finger,
            'Paz detectada': self.action_peace_sign,
            'Polegar para cima detectado': self.action_thumb_up,
            'Polegar para baixo detectado': self.action_thumb_down,
            'OK detectado': self.action_ok_sign,
            'Pinça detectada': self.action_pinch,
            'Sorriso detectado': self.action_smile,
            'Boca aberta detectada': self.action_mouth_open,
            'Piscadela esquerda detectada': self.action_left_wink,
            'Piscadela direita detectada': self.action_right_wink,
            'Olhos fechados detectados': self.action_eyes_closed,
            'Olhos arregalados detectados': self.action_wide_eyes,
            'Sobrancelhas levantadas detectadas': self.action_raised_eyebrows,
            'joia': self
        }

    def create_landmarker(self):
        if not self.model_path.exists():
            raise RuntimeError(f'Modelo não encontrado: {self.model_path}')

        base_options = BaseOptions(model_asset_path=str(self.model_path))
        options = HolisticLandmarkerOptions(
            base_options=base_options,
            running_mode=VisionTaskRunningMode.VIDEO,
        )
        print(f"[1] Carregando modelo de Holistic: {self.model_path.name}")
        return HolisticLandmarker.create_from_options(options)

    def initialize_camera(self):
        camera = cv2.VideoCapture(self.camera_id)
        if not camera.isOpened():
            raise RuntimeError('Falha ao abrir a câmera. Verifique o dispositivo e tente novamente.')
        print('[2] Inicialização: câmera disponível.')
        return camera

    def capture_frame(self, camera):
        success, frame = camera.read()
        if not success:
            print('[3] Captura: falha ao ler frame. Tentando novamente...')
            return None
        return cv2.flip(frame, 1)

    def extract_landmarks(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=np.asarray(frame_rgb))
        timestamp_ms = int(time.time() * 1000)
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def filter_decision(self, results, frame_shape):
        face_actions = self.detect_face_expression(results, frame_shape)
        hand_actions = self.detect_hand_gesture(results, frame_shape)
        libras_actions = self.detect_libras_letters(results, frame_shape)
        return face_actions + hand_actions + libras_actions

    def trigger_output(self, actions):
        if not actions:
            self.last_actions = []
            return

        if actions == self.last_actions:
            return

        self.last_actions = actions
        active_outputs = []
        for action in actions:
            if action.startswith('LIBRAS:'):
                self.action_libras_letter(action)
                continue
            handler = self.action_handlers.get(action)
            if handler:
                handler()
            else:
                active_outputs.append(action)

        if active_outputs:
            print('[5] Ação de saída:', ' | '.join(active_outputs))

    def run(self):
        camera = self.initialize_camera()
        self.running = True
        print('[4] Executando loop de captura em tempo real...')

        while self.running:
            frame = self.capture_frame(camera)
            if frame is None:
                continue

            results = self.extract_landmarks(frame)
            action = self.filter_decision(results, frame.shape)
            self.trigger_output(action)
            self.render_frame(frame, results, action)

            if cv2.waitKey(1) & 0xFF == 27:
                self.running = False

        camera.release()
        self.landmarker.close()
        cv2.destroyAllWindows()

    def detect_hand_gesture(self, results, frame_shape):
        actions = []
        if results.left_hand_landmarks:
            actions.extend(self.classify_hand(results.left_hand_landmarks, frame_shape))
        if results.right_hand_landmarks:
            actions.extend(self.classify_hand(results.right_hand_landmarks, frame_shape))
        return actions

    def classify_hand(self, hand_landmarks, frame_shape):
        landmarks = hand_landmarks
        tip_ids = [4, 8, 12, 16, 20]
        pip_ids = [3, 6, 10, 14, 18]

        finger_open = []
        for tip_id, pip_id in zip(tip_ids, pip_ids):
            tip = landmarks[tip_id]
            pip = landmarks[pip_id]
            finger_open.append(tip.y < pip.y)

        open_fingers = sum(finger_open)
        actions = []

        if open_fingers == 5:
            actions.append('Mão aberta detectada')
        elif open_fingers == 0:
            if self.is_thumb_up(landmarks):
                actions.append('Polegar para cima detectado')
            elif self.is_thumb_down(landmarks):
                actions.append('Polegar para baixo detectado')
            else:
                actions.append('Punho fechado detectado')
        else:
            if finger_open[1] and finger_open[2] and not finger_open[3] and not finger_open[4]:
                actions.append('Paz detectada')
            if self.are_points_close(landmarks[4], landmarks[8], frame_shape, max_distance=0.05):
                if finger_open[2] and finger_open[3] and finger_open[4]:
                    actions.append('OK detectado')
                else:
                    actions.append('Pinça detectada')
            if open_fingers == 1 and finger_open[1]:
                actions.append('Indicador apontando')

        return actions

    def is_thumb_up(self, landmarks):
        return landmarks[4].y + 0.03 < landmarks[0].y

    def is_thumb_down(self, landmarks):
        return landmarks[4].y > landmarks[0].y + 0.03

    def are_points_close(self, point1, point2, frame_shape, max_distance=0.05):
        return self.distance(point1, point2, frame_shape) < max_distance

    def detect_libras_letters(self, results, frame_shape):
        letters = []
        if results.right_hand_landmarks:
            letter = self.classify_libras(results.right_hand_landmarks, frame_shape, hand_side='direita')
            if letter:
                letters.append(letter)
        if results.left_hand_landmarks:
            letter = self.classify_libras(results.left_hand_landmarks, frame_shape, hand_side='esquerda')
            if letter:
                letters.append(letter)
        return letters

    def classify_libras(self, landmarks, frame_shape, hand_side='direita'):
        finger_open = {
            'thumb': self.thumb_is_extended(landmarks, frame_shape),
            'index': self.finger_is_open(landmarks, 8, 6),
            'middle': self.finger_is_open(landmarks, 12, 10),
            'ring': self.finger_is_open(landmarks, 16, 14),
            'pinky': self.finger_is_open(landmarks, 20, 18),
        }

        if self.is_libras_A(landmarks, finger_open, frame_shape):
            return 'LIBRAS: A'
        if self.is_libras_B(finger_open):
            return 'LIBRAS: B'
        if self.is_libras_C(landmarks, finger_open, frame_shape):
            return 'LIBRAS: C'
        if self.is_libras_D(landmarks, finger_open, frame_shape):
            return 'LIBRAS: D'
        if self.is_libras_E(finger_open, landmarks, frame_shape):
            return 'LIBRAS: E'
        if self.is_libras_F(landmarks, finger_open, frame_shape):
            return 'LIBRAS: F'
        if self.is_libras_G(landmarks, finger_open, frame_shape):
            return 'LIBRAS: G'
        if self.is_libras_H(finger_open):
            return 'LIBRAS: H'
        if self.is_libras_I(finger_open):
            return 'LIBRAS: I'
        if self.is_libras_J(finger_open, landmarks, frame_shape):
            return 'LIBRAS: J'
        if self.is_libras_K(landmarks, finger_open, frame_shape):
            return 'LIBRAS: K'
        if self.is_libras_L(finger_open):
            return 'LIBRAS: L'
        if self.is_libras_M(landmarks, finger_open, frame_shape):
            return 'LIBRAS: M'
        if self.is_libras_N(landmarks, finger_open, frame_shape):
            return 'LIBRAS: N'
        if self.is_libras_O(landmarks, finger_open, frame_shape):
            return 'LIBRAS: O'
        if self.is_libras_P(landmarks, finger_open, frame_shape):
            return 'LIBRAS: P'
        if self.is_libras_Q(landmarks, finger_open, frame_shape):
            return 'LIBRAS: Q'
        if self.is_libras_R(landmarks, finger_open, frame_shape):
            return 'LIBRAS: R'
        if self.is_libras_S(finger_open, landmarks, frame_shape):
            return 'LIBRAS: S'
        if self.is_libras_T(landmarks, finger_open, frame_shape):
            return 'LIBRAS: T'
        if self.is_libras_U(finger_open, landmarks, frame_shape):
            return 'LIBRAS: U'
        if self.is_libras_V(landmarks, finger_open, frame_shape):
            return 'LIBRAS: V'
        if self.is_libras_W(finger_open):
            return 'LIBRAS: W'
        if self.is_libras_X(landmarks, finger_open):
            return 'LIBRAS: X'
        if self.is_libras_Y(finger_open):
            return 'LIBRAS: Y'
        if self.is_libras_Z(landmarks, finger_open, frame_shape):
            return 'LIBRAS: Z'
        return None

    def finger_is_open(self, landmarks, tip_idx, pip_idx):
        return landmarks[tip_idx].y < landmarks[pip_idx].y

    def thumb_is_extended(self, landmarks, frame_shape):
        return self.distance(landmarks[4], landmarks[2], frame_shape) > 0.10

    def thumb_is_close_to(self, landmarks, target_idx, frame_shape, max_distance=0.05):
        return self.are_points_close(landmarks[4], landmarks[target_idx], frame_shape, max_distance=max_distance)

    def is_fist(self, finger_open):
        return not any((finger_open['index'], finger_open['middle'], finger_open['ring'], finger_open['pinky']))

    def is_libras_A(self, landmarks, finger_open, frame_shape):
        return self.is_fist(finger_open) and finger_open['thumb']

    def is_libras_B(self, finger_open):
        return finger_open['index'] and finger_open['middle'] and finger_open['ring'] and finger_open['pinky'] and not finger_open['thumb']

    def is_libras_C(self, landmarks, finger_open, frame_shape):
        return finger_open['thumb'] and finger_open['index'] and finger_open['middle'] and finger_open['ring'] and finger_open['pinky'] and self.are_points_close(landmarks[8], landmarks[20], frame_shape, max_distance=0.17)

    def is_libras_D(self, landmarks, finger_open, frame_shape):
        return finger_open['index'] and not finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and self.thumb_is_close_to(landmarks, 10, frame_shape)

    def is_libras_E(self, finger_open, landmarks, frame_shape):
        return self.is_fist(finger_open) and not finger_open['thumb'] and self.thumb_is_close_to(landmarks, 12, frame_shape)

    def is_libras_F(self, landmarks, finger_open, frame_shape):
        return finger_open['thumb'] and finger_open['index'] and finger_open['middle'] and finger_open['ring'] and finger_open['pinky'] and self.thumb_is_close_to(landmarks, 8, frame_shape)

    def is_libras_G(self, landmarks, finger_open, frame_shape):
        return finger_open['thumb'] and finger_open['index'] and not finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and landmarks[8].x > landmarks[4].x

    def is_libras_H(self, finger_open):
        return finger_open['index'] and finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky']

    def is_libras_I(self, finger_open):
        return finger_open['pinky'] and not finger_open['index'] and not finger_open['middle'] and not finger_open['ring']

    def is_libras_J(self, finger_open, landmarks, frame_shape):
        return self.is_libras_I(finger_open) and landmarks[20].x < landmarks[18].x

    def is_libras_K(self, landmarks, finger_open, frame_shape):
        return finger_open['index'] and finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and finger_open['thumb'] and self.thumb_is_between(landmarks)

    def is_libras_L(self, finger_open):
        return finger_open['thumb'] and finger_open['index'] and not finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky']

    def is_libras_M(self, landmarks, finger_open, frame_shape):
        return self.is_fist(finger_open) and self.thumb_is_under(landmarks, [8, 12, 16], frame_shape)

    def is_libras_N(self, landmarks, finger_open, frame_shape):
        return self.is_fist(finger_open) and self.thumb_is_under(landmarks, [8, 12], frame_shape)

    def is_libras_O(self, landmarks, finger_open, frame_shape):
        return all(finger_open.values()) and self.are_points_close(landmarks[8], landmarks[20], frame_shape, max_distance=0.12)

    def is_libras_P(self, landmarks, finger_open, frame_shape):
        return self.is_libras_K(landmarks, finger_open, frame_shape) and landmarks[8].y > landmarks[6].y

    def is_libras_Q(self, landmarks, finger_open, frame_shape):
        return finger_open['thumb'] and finger_open['index'] and not finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and landmarks[8].y > landmarks[6].y

    def is_libras_R(self, landmarks, finger_open, frame_shape):
        return finger_open['index'] and finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and landmarks[8].x > landmarks[12].x

    def is_libras_S(self, finger_open, landmarks, frame_shape):
        return self.is_fist(finger_open) and self.thumb_is_close_to(landmarks, 8, frame_shape)

    def is_libras_T(self, landmarks, finger_open, frame_shape):
        return self.is_fist(finger_open) and self.thumb_is_under(landmarks, [8, 12], frame_shape) and self.thumb_is_close_to(landmarks, 6, frame_shape)

    def is_libras_U(self, finger_open, landmarks, frame_shape):
        return finger_open['index'] and finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and self.are_points_close(landmarks[8], landmarks[12], frame_shape, max_distance=0.08)

    def is_libras_V(self, landmarks, finger_open, frame_shape):
        return finger_open['index'] and finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and not self.are_points_close(landmarks[8], landmarks[12], frame_shape, max_distance=0.08)

    def is_libras_W(self, finger_open):
        return finger_open['index'] and finger_open['middle'] and finger_open['ring'] and not finger_open['pinky']

    def is_libras_X(self, landmarks, finger_open):
        return not finger_open['thumb'] and self.finger_is_bent(landmarks, 8, 6) and not finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky']

    def is_libras_Y(self, finger_open):
        return finger_open['thumb'] and finger_open['pinky'] and not finger_open['index'] and not finger_open['middle'] and not finger_open['ring']

    def is_libras_Z(self, landmarks, finger_open, frame_shape):
        return finger_open['index'] and not finger_open['middle'] and not finger_open['ring'] and not finger_open['pinky'] and not self.is_libras_G(landmarks, finger_open, frame_shape)

    def thumb_is_between(self, landmarks):
        return landmarks[4].x > min(landmarks[8].x, landmarks[12].x) and landmarks[4].x < max(landmarks[8].x, landmarks[12].x)

    def thumb_is_under(self, landmarks, finger_indices, frame_shape):
        thumb_y = landmarks[4].y
        return all(thumb_y > landmarks[idx].y for idx in finger_indices)

    def finger_is_bent(self, landmarks, tip_idx, pip_idx):
        return landmarks[tip_idx].y > landmarks[pip_idx].y

    def detect_face_expression(self, results, frame_shape):
        actions = []
        if not results.face_landmarks:
            return actions

        landmarks = results.face_landmarks
        mouth_width = self.distance(landmarks[61], landmarks[291], frame_shape)
        mouth_height = self.distance(landmarks[13], landmarks[14], frame_shape)
        left_eye_ratio = self.eye_aspect_ratio(landmarks, 33, 133, 159, 145, frame_shape)
        right_eye_ratio = self.eye_aspect_ratio(landmarks, 362, 263, 386, 374, frame_shape)

        if left_eye_ratio < 0.12 and right_eye_ratio < 0.12:
            actions.append('Olhos fechados detectados')
        else:
            if left_eye_ratio < 0.12 and right_eye_ratio > 0.20:
                actions.append('Piscadela esquerda detectada')
            if right_eye_ratio < 0.12 and left_eye_ratio > 0.20:
                actions.append('Piscadela direita detectada')
            if left_eye_ratio > 0.30 and right_eye_ratio > 0.30:
                actions.append('Olhos arregalados detectados')

        if self.are_eyebrows_raised(landmarks):
            actions.append('Sobrancelhas levantadas detectadas')
        if self.is_mouth_open(mouth_height, frame_shape):
            actions.append('Boca aberta detectada')
        if self.is_smiling(mouth_width, mouth_height):
            actions.append('Sorriso detectado')

        return actions

    def eye_aspect_ratio(self, landmarks, left_idx, right_idx, top_idx, bottom_idx, frame_shape):
        width = self.distance(landmarks[left_idx], landmarks[right_idx], frame_shape)
        height = self.distance(landmarks[top_idx], landmarks[bottom_idx], frame_shape)
        return height / max(width, 1e-6)

    def are_eyebrows_raised(self, landmarks):
        left_eye_top = landmarks[159].y
        right_eye_top = landmarks[386].y
        left_eyebrow = self.average_y(landmarks, [70, 63, 105])
        right_eyebrow = self.average_y(landmarks, [300, 293, 334])
        return (left_eye_top - left_eyebrow) > 0.03 and (right_eye_top - right_eyebrow) > 0.03

    def is_mouth_open(self, mouth_height, frame_shape):
        return mouth_height > 0.06 or (mouth_height / max(frame_shape[0], 1e-6)) > 0.045

    def is_smiling(self, mouth_width, mouth_height):
        return mouth_width / max(mouth_height, 1e-6) > 2.2 and mouth_height < 0.08

    @staticmethod
    def average_y(landmarks, indices):
        return sum(landmarks[i].y for i in indices) / len(indices)

    def action_open_hand(self):
        print('[5] Ação de saída: Mão aberta => exibir painel de status')

    def action_closed_fist(self):
        print('[5] Ação de saída: Punho fechado => preparar comando de bloqueio')

    def action_pointing_finger(self):
        print('[5] Ação de saída: Indicador apontando => selecionar item visual')

    def action_peace_sign(self):
        print('[5] Ação de saída: Paz => ativar modo colaborativo')

    def action_thumb_up(self):
        print('[5] Ação de saída: Polegar para cima => confirmar ou aceitar ação')

    def action_thumb_down(self):
        print('[5] Ação de saída: Polegar para baixo => rejeitar ou cancelar tarefa')

    def action_ok_sign(self):
        print('[5] Ação de saída: OK => validar entrada ou ajuste')

    def action_libras_letter(self, action):
        print(f'[5] Ação de saída: {action} => reconhecimento de letra LIBRAS')

    def action_pinch(self):
        print('[5] Ação de saída: Pinça => iniciar seleção precisa')

    def action_smile(self):
        print('[5] Ação de saída: Sorriso => confirmar ação ou seguir fluxo')

    def action_mouth_open(self):
        print('[5] Ação de saída: Boca aberta => acionar assistente de voz')

    def action_left_wink(self):
        print('[5] Ação de saída: Piscadela esquerda => acionar comando rápido')

    def action_right_wink(self):
        print('[5] Ação de saída: Piscadela direita => alternar foco ou próxima opção')

    def action_eyes_closed(self):
        print('[5] Ação de saída: Olhos fechados => pausar ou suspender o monitoramento')

    def action_wide_eyes(self):
        print('[5] Ação de saída: Olhos arregalados => sinal de atenção ou alerta')

    def action_raised_eyebrows(self):
        print('[5] Ação de saída: Sobrancelhas levantadas => exibir sugestão ou dica')

    def render_frame(self, frame, results, action):
        if results.face_landmarks:
            drawing_utils.draw_landmarks(frame, results.face_landmarks)
        if results.left_hand_landmarks:
            drawing_utils.draw_landmarks(frame, results.left_hand_landmarks)
        if results.right_hand_landmarks:
            drawing_utils.draw_landmarks(frame, results.right_hand_landmarks)

        status = ' | '.join(action) if action else 'Nenhum gesto/feição cadastrado detectado'
        cv2.putText(frame, f'Output: {status}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, 'Pressione ESC para sair', (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow('Interacao Humano-Computador - Visao', frame)

    @staticmethod
    def distance(point1, point2, frame_shape):
        frame_height, frame_width, _ = frame_shape
        x1, y1 = int(point1.x * frame_width), int(point1.y * frame_height)
        x2, y2 = int(point2.x * frame_width), int(point2.y * frame_height)
        return math.hypot(x2 - x1, y2 - y1) / max(frame_width, frame_height)


if __name__ == '__main__':
    engine = InteractionEngine()
    engine.run()
