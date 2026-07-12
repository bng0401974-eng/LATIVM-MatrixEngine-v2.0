import time


def run_benchmarked_task():
    # Почеток на мерење
    start_time = time.perf_counter()

    # ТУКА ЌЕ ОДИ ТВОЈАТА МАТЕМАТИЧКА ЛОГИКА / ТЕНЗОРСКИ ОПЕРАЦИИ
    # ...

    # Крај на мерење
    end_time = time.perf_counter()

    execution_time = (end_time - start_time) * 1000
    print(f"--- Време на извршување: {execution_time:.2f} ms ---")


# Повик на функцијата
run_benchmarked_task()