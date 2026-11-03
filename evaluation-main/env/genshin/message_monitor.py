from flask import Flask, request, jsonify
from threading import Thread
from queue import Queue
from werkzeug.serving import make_server

class MessageMonitor:
    def __init__(self, port=17273):
        self.app = Flask(__name__)
        self.port = port
        self.message_queue = Queue()
        self.server = None  # 关键点：保存server对象

        @self.app.route('/', methods=['POST'])
        def receive_message():
            try:
                message = request.get_json()
                print('收到消息:', message)
                # print("monitor id =", id(self), "queue id =", id(self.message_queue))
                self.message_queue.put(message)
                return jsonify({'status': 'success'}), 200
            except Exception as e:
                print('错误:', str(e))
                return jsonify({'status': 'error', 'message': str(e)}), 400

    def start(self):
        def run():
            self.server = make_server('0.0.0.0', self.port, self.app)
            self.server.serve_forever()

        self.flask_thread = Thread(target=run)
        self.flask_thread.daemon = True
        self.flask_thread.start()
        print(f'消息监控服务器启动在 http://localhost:{self.port}')

    def end(self):
        if self.server:
            self.server.shutdown()
            self.flask_thread.join()   # 等待线程结束
            print("消息监控服务器已关闭")

    def get_message(self):
        try:
            if not self.message_queue.empty():
                return self.message_queue.get_nowait()
        except:
            pass
        return None

    def get_all_messages(self):
        messages = []
        try:
            while not self.message_queue.empty():
                messages.append(self.message_queue.get_nowait())
        except:
            pass
        return messages

    def clear_messages(self):
        while not self.message_queue.empty():
            try:
                self.message_queue.get_nowait()
            except:
                break