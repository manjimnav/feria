"""Check the allocated GPU, then run a SAGRA script in the same Python process."""
import os
import runpy
import socket
import subprocess
import sys


def check_gpu():
    subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                    '--format=csv,noheader'], check=True)
    import tensorflow as tf

    print(f'Python {sys.version.split()[0]} | TensorFlow {tf.__version__} | '
          f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES", "sin definir")}',
          flush=True)
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('TensorFlow no detecta ninguna GPU utilizable')
    # Force a real CUDA operation and synchronize it; do not accept CPU fallback.
    previous_placement = tf.config.get_soft_device_placement()
    tf.config.set_soft_device_placement(False)
    try:
        with tf.device('/GPU:0'):
            tf.matmul(tf.ones((2, 2)), tf.ones((2, 2))).numpy()
    finally:
        tf.config.set_soft_device_placement(previous_placement)
    print(f'GPU comprobada: {gpus[0].name}', flush=True)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit('Uso: slurm_run.py SCRIPT [ARGUMENTOS...]')
    try:
        check_gpu()
    except Exception as error:
        raise SystemExit(
            f'Comprobación de GPU fallida en {socket.gethostname()}: {error}.\n'
            'No se inicia el experimento. Revisa la asignación GPU, los módulos '
            'CUDA/TensorFlow y el estado del nodo con administración del clúster.') from error
    if os.environ.get('SAGRA_CHECK_ONLY') == '1':
        return
    sys.argv = args
    runpy.run_path(args[0], run_name='__main__')


if __name__ == '__main__':
    main()
