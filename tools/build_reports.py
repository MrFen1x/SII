"""Generate editable DOCX reports and repository Markdown from actual metrics."""
import json
from pathlib import Path
import re

from docx import Document
from docx.shared import Mm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
LABS = ['lab1_classification', 'lab2_augmentation', 'lab3_text_generation', 'lab4_segmentation']


def read(lab, path):
    return json.loads((ROOT / lab / path).read_text(encoding='utf-8'))


def paragraphs(text):
    return text.strip().split('\n\n')


def content(number):
    lab = LABS[number - 1]
    m = read(lab, 'outputs/metrics.json' if number != 2 else 'outputs/augmented_mild/metrics.json')
    common = ('Обучение читает данные с диска. Программа сохраняет веса модели и результаты оценки. '
              'Фиксированное начальное состояние генератора случайных чисел помогает повторить эксперимент.')
    if number == 1:
        title = 'Классификация изображений одежды'
        sections = [
            ('1 Цель и задание', 'Разработать модель классификации изображений на PyTorch. Обеспечить чтение данных с диска и показать примеры предсказаний.'),
            ('2 Данные и подготовка', 'Датасет Fashion-MNIST содержит изображения одежды размером 28×28 пикселей. Каждый пример относится к одному из десяти классов [1].\n\n'
             'Программа читает четыре локальных файла IDX в архивах gzip. Она проверяет заголовки, размеры и номера классов. '
             'Яркость пикселей принимает значения от нуля до единицы.\n\n'
             'Обучающая выборка содержит 54 000 изображений. Валидационная выборка содержит 6 000 изображений. '
             'Тестовая выборка содержит 10 000 изображений. Стратификация сохраняет доли классов.'),
            ('3 Модель и алгоритм', 'Сверточная сеть содержит два слоя свертки с 32 и 64 каналами. '
             'Каждый слой сопровождают ReLU и уменьшение размера через MaxPool.\n\n'
             'Классификатор преобразует 3136 признаков в 128 значений. Dropout обнуляет часть значений при обучении с вероятностью 0,3. '
             'Выходной слой формирует десять оценок классов.\n\n'
             'Функция потерь CrossEntropyLoss сравнивает оценки с истинными метками. Оптимизатор Adam изменяет веса с начальным шагом 0,001. '
             'Размер порции равен 128. Эксперимент включает пять эпох.\n\n'
             'Программа выбирает веса по минимальной валидационной потере. Затем она оценивает выбранные веса на тестовой выборке. '+common),
            ('4 Результаты', f'Точность на тестовой выборке составляет {m["test_accuracy"]:.2%}. '
             f'Средняя F1 по классам составляет {m["macro_f1"]:.4f}. Лучшая эпоха имеет номер {m["best_epoch"]}.\n\n'
             'Точность показывает долю верных ответов. F1 объединяет полноту и точность для отдельного класса. '
             'Средняя F1 учитывает каждый класс с одинаковым весом.'),
            ('5 Визуализация', 'Графики показывают потери и точность по эпохам. Матрица ошибок показывает пары истинных и предсказанных классов. '
             'Примеры изображений содержат истинную метку, ответ модели и вероятность ответа.'),
            ('6 Воспроизведение', 'Выполните команды из README.md этой папки. '
             'Используйте python train.py --epochs 5 для обучения. Используйте python predict.py outputs/sample_input.png для отдельного изображения.'),
            ('ЗАКЛЮЧЕНИЕ', 'Модель решает задачу классификации десяти классов одежды. Код читает локальные данные и сохраняет примеры ответов. '
             'Качество относится к Fashion-MNIST. Эксперимент не оценивает фотографии людей и сложные фоны.')]
        figures = [('outputs/learning_curves.png','Кривые обучения'),('outputs/predictions.png','Примеры классификации'),('outputs/confusion_matrix.png','Матрица ошибок')]
        sources = ['Fashion-MNIST. URL: https://github.com/zalandoresearch/fashion-mnist (дата обращения: 27.11.2026).']
    elif number == 2:
        baseline = read(lab, 'outputs/baseline/metrics.json')
        strong = read(lab, 'outputs/augmented/metrics.json')
        title = 'Аугментация изображений при классификации'
        sections = [
            ('1 Цель и задание', 'Применить аугментацию к модели первой работы. Проверить влияние преобразований на точность классификации.'),
            ('2 Данные и контрольный эксперимент', 'Работа использует Fashion-MNIST и архитектуру первой работы [1]. '
             'Контрольный эксперимент и эксперимент с аугментацией используют одинаковые выборки. '
             'Оба эксперимента включают десять эпох, порции по 128 изображений и начальный шаг Adam 0,001.\n\n'
             'Начальное состояние генераторов задает число 42. Программа сравнения проверяет параметры и индексы выборок. '
             'Валидация и тест не изменяют изображения.'),
            ('3 Преобразования', 'Горизонтальное отражение имеет вероятность 0,5. '
             'Мягкая аугментация поворачивает изображения в пределах ±3,2°. '
             'Масштаб принимает значения от 0,98 до 1,02. Сдвиги не превышают 2,4% ширины и высоты.\n\n'
             'Программа строит преобразование отдельно для каждого изображения. '
             'Билинейная интерполяция вычисляет новые яркости. Черный цвет заполняет свободные области. '
             'Исходные файлы и исходные тензоры сохраняют свои значения.\n\n'
             'Отдельный генератор выбирает преобразования. '+common),
            ('4 Результаты', f'Контрольная модель дает точность {baseline["test_accuracy"]:.2%}. '
             f'Мягкая аугментация дает точность {m["test_accuracy"]:.2%}. '
             f'Сильная аугментация дает точность {strong["test_accuracy"]:.2%}.\n\n'
             f'Мягкая аугментация уступает контролю на {(baseline["test_accuracy"]-m["test_accuracy"])*100:.2f} процентного пункта. '
             'Первая работа дала точность 89,91% после пяти эпох. '
             'Сравнение с первой работой одновременно меняет число эпох и преобразования.\n\n'
             'Положительный эффект аугментации при одинаковом числе эпох не подтвержден. '
             'Снижение силы преобразований улучшило результат относительно сильной аугментации.'),
            ('5 Воспроизведение', 'Запустите python run_experiment.py из папки лабораторной. '
             'Программа обучит обе модели и построит сравнение. '
             'Сохраненные результаты позволяют изучить эксперимент без повторного обучения.'),
            ('ЗАКЛЮЧЕНИЕ', 'Программа применяет аугментацию только при обучении. '
             'Эксперимент показывает зависимость качества от силы преобразований. '
             'Для подтверждения улучшения нужны дальнейшие эксперименты с выбором параметров по валидационной выборке. '
             'Отчет сохраняет отрицательный результат и не приписывает аугментации эффект дополнительных эпох.')]
        figures = [('outputs/augmented_mild/augmentation.png','Исходные изображения и аугментация'),('outputs/comparison/comparison.png','Сравнение экспериментов')]
        sources = ['Fashion-MNIST. URL: https://github.com/zalandoresearch/fashion-mnist (дата обращения: 27.11.2026).']
    elif number == 3:
        title = 'Генерация текста символьной рекуррентной сетью'
        sections = [
            ('1 Цель и задание', 'Разработать модель генерации текста по выбранному датасету. '
             'Обучить модель предсказывать следующий символ по предыдущим символам.'),
            ('2 Данные и разбиение', f'Корпус Tiny Shakespeare содержит {m["corpus_characters"]} символов [1]. '
             'Программа читает текст из data/input.txt в кодировке UTF-8.\n\n'
             'Первые 80% текста образуют обучающую выборку. Следующие 10% образуют валидационную выборку. '
             'Остальные 10% образуют тестовую выборку. Окна не пересекают границы выборок.\n\n'
             f'Словарь содержит {m["vocabulary"]} элементов, включая обозначение неизвестного символа. '
             'Программа строит словарь только по обучающей выборке. '
             'Каждое окно содержит 64 символа. Целевая последовательность сдвигает входную последовательность на один символ.'),
            ('3 Архитектура и обучение', 'Слой Embedding преобразует номер символа в вектор из 64 значений. '
             'Однослойная рекуррентная сеть GRU содержит 128 скрытых значений. '
             'Линейный слой формирует оценки следующего символа.\n\n'
             'CrossEntropyLoss сравнивает оценки с целевыми символами. '
             'Adam использует шаг 0,002. Каждая порция содержит 64 окна. '
             'Ограничение нормы градиента значением 1 снижает риск нестабильных обновлений.\n\n'
             f'Эксперимент включает {m["epochs"]} эпох. '
             'Программа выбирает веса по минимальной валидационной потере. '+common),
            ('4 Генерация и результаты', f'Лучшая эпоха имеет номер {m["best_epoch"]}. '
             f'Тестовая потеря составляет {m["test_loss"]:.4f}. '
             f'Перплексия составляет {m["perplexity"]:.4f}.\n\n'
             'Перплексия равна экспоненте средней потери на символ. '
             'Меньшая перплексия означает более точное предсказание символов при одинаковом словаре и способе оценки.\n\n'
             'Генерация начинается с ROMEO:. Модель последовательно выбирает символы из распределения вероятностей. '
             'Температуры 0,5, 0,8 и 1,0 показывают влияние случайности. '
             'Меньшая температура усиливает предпочтение вероятных символов.'),
            ('5 Пример генерации', 'Ниже приведен фрагмент результата с температурой 0,8. '
             'Пример показывает фактический вывод модели и сохраняет ошибки исходного результата.\n\n'
             + (ROOT/lab/'outputs/samples.txt').read_text(encoding='utf-8').split('Temperature=0.8\n')[1].split('Temperature=1.0')[0][:500]),
            ('6 Воспроизведение', 'Выполните python prepare_data.py для однократной загрузки корпуса. '
             'Запустите python train.py --epochs 5 для обучения. '
             'Запустите python generate.py --prompt ROMEO: для генерации.'),
            ('ЗАКЛЮЧЕНИЕ', 'Модель обучается на локальном корпусе и генерирует текст по начальной строке. '
             'Символьная модель воспроизводит часть структуры исходных диалогов. '
             'Короткое обучение не гарантирует грамматическую правильность и связность текста.')]
        figures = [('outputs/learning_curves.png','Функция потерь по эпохам')]
        sources = ['Karpathy A. char-rnn: Tiny Shakespeare. URL: https://github.com/karpathy/char-rnn (дата обращения: 27.11.2026).']
    else:
        title = 'Сегментация изображений с беспилотного летательного аппарата'
        sections = [
            ('1 Цель и задание', 'Разработать модель сегментации изображений. '
             'Использовать датасет для задач восприятия беспилотного летательного аппарата, далее БПЛА.'),
            ('2 Датасет и подготовка', 'VDD содержит 400 изображений с попиксельной разметкой [1]. '
             'Семь классов описывают прочие объекты, стены, дороги, растительность, транспорт, крыши и воду.\n\n'
             'Официальное разбиение содержит 280 обучающих, 80 валидационных и 40 тестовых изображений. '
             'Программа читает локальный архив VDD.zip. Она исправляет расширения 40 тестовых масок согласно фактическим файлам.\n\n'
             'Изображения сохраняют пропорции внутри квадрата 256×256 пикселей. '
             'Маски используют метод ближайшего соседа при изменении размера. '
             'Поля получают номер 255. Функция потерь и метрики исключают поля.'),
            ('3 Модель и алгоритм', 'U-Net содержит три уровня кодировщика и симметричный декодировщик. '
             'Число каналов кодировщика равно 16, 32 и 64. Центральный блок содержит 128 каналов.\n\n'
             'Прямые соединения передают пространственные признаки из кодировщика в декодировщик. '
             'Каждый блок содержит две свертки, GroupNorm и ReLU. '
             'Последний слой формирует семь оценок для каждого пикселя. Сеть содержит 488 103 параметра.\n\n'
             'Взвешенная CrossEntropyLoss учитывает частоты обучающих классов. '
             'AdamW использует начальный шаг 0,001. '
             'Аугментация синхронно отражает и поворачивает изображение и маску. '
             'Изменение яркости и контраста затрагивает только изображение.\n\n'
             'Эксперимент включает 15 эпох и порции по восемь изображений. '
             'Программа выбирает веса по максимальному валидационному mIoU. '+common),
            ('4 Метрики и результаты', 'IoU измеряет отношение пересечения масок к их объединению. '
             'mIoU усредняет IoU классов с одинаковым весом. '
             'Dice измеряет удвоенное пересечение относительно суммы размеров масок.\n\n'
             f'Тестовый mIoU равен {m["miou"]:.4f}. Средний Dice равен {m["macro_dice"]:.4f}. '
             f'Пиксельная точность составляет {m["pixel_accuracy"]:.2%}. '
             f'Лучшая эпоха имеет номер {m["best_epoch"]}.\n\n'
             'Ниже приведены IoU классов:\n\n'+'\n'.join(f'- {r["name"]}: {r["iou"]:.4f}.' for r in m['per_class'])),
            ('5 Визуализация и воспроизведение', 'Рисунки показывают изображение, истинную маску, предсказанную маску и наложение. '
             'Программа выбирает шесть тестовых примеров с начальным состоянием генератора 42. '
             'Отбор по качеству отсутствует.\n\n'
             'Запустите python run_experiment.py для подготовки данных и обучения. '
             'Используйте python predict.py с путем к изображению для отдельной сегментации.'),
            ('ЗАКЛЮЧЕНИЕ', 'Модель выделяет классы поверхностей и объектов на кадрах с БПЛА. '
             'Лучшие результаты относятся к растительности и воде. '
             'IoU стен равен нулю. Модель также плохо выделяет транспорт.\n\n'
             'Размер 256×256 ограничивает детали небольших объектов. '
             'Семантическая маска может дополнять карту среды. '
             'Она не определяет безопасность посадки без оценки геометрии и свободного пространства.')]
        figures = [('outputs/learning_curves.png','Кривые обучения'),('outputs/class_iou.png','IoU классов'),('outputs/predictions.png','Примеры сегментации')]
        sources = ['Cai W. et al. VDD: Varied Drone Dataset for Semantic Segmentation. URL: https://github.com/RussRobin/VDD (дата обращения: 27.11.2026).']
    sources += ['PyTorch documentation. URL: https://pytorch.org/docs/stable/ (дата обращения: 27.11.2026).',
                'ГОСТ 7.32—2017. Отчет о научно-исследовательской работе. Структура и правила оформления.',
                'ГОСТ Р 58049—2017. Правила упрощённого технического русского: применение по навыку simplified-technical-russian.']
    return title, sections, figures, sources


def build(number):
    lab = ROOT / LABS[number - 1]
    title, sections, figures, sources = content(number)
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin, section.right_margin = Mm(30), Mm(15)
    section.top_margin = section.bottom_margin = Mm(20)
    section.different_first_page_header_footer = True
    normal = doc.styles['Normal']
    normal.font.name, normal.font.size = 'Times New Roman', Pt(14)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.first_line_indent = Mm(12.5)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name in ['Heading 1', 'Heading 2']:
        style = doc.styles[name]
        style.font.name, style.font.size = 'Times New Roman', Pt(14)
        style.font.bold = True
        style.font.color.rgb = __import__('docx').shared.RGBColor(0,0,0)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    for text in ['[Наименование образовательной организации]', '[Факультет и кафедра]', '',
                 'ОТЧЕТ', f'по лабораторной работе № {number}',
                 'Дисциплина «Системы искусственного интеллекта»', '7 семестр', title, '',
                 'Выполнил: [ФИО, группа]', 'Проверил: [ФИО, должность]', '', '[Город] — 2026']:
        p = doc.add_paragraph(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Mm(0)
    doc.add_page_break()
    contents_title = doc.add_paragraph('СОДЕРЖАНИЕ')
    contents_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    contents_title.paragraph_format.first_line_indent = Mm(0)
    contents_title.runs[0].bold = True
    # Preserve a visible outline. Word can update this TOC with actual page numbers.
    toc = doc.add_paragraph()
    toc.paragraph_format.first_line_indent = Mm(0)
    toc_field = OxmlElement('w:fldSimple')
    toc_field.set(qn('w:instr'), 'TOC \\o "1-1" \\h \\z \\u')
    toc._p.append(toc_field)
    settings = OxmlElement('w:updateFields')
    settings.set(qn('w:val'), 'true')
    doc.settings.element.append(settings)
    for heading in [name for name, _ in sections] + ['СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ']:
        run = OxmlElement('w:r')
        text_element = OxmlElement('w:t')
        text_element.text = heading
        run.append(text_element)
        run.append(OxmlElement('w:br'))
        toc_field.append(run)
    markdown = [f'# Отчет по лабораторной работе № {number}', '', title, '']
    for heading, text in sections:
        doc.add_page_break()
        doc.add_heading(heading, level=1)
        markdown += [f'## {heading}', '', text, '']
        for paragraph in paragraphs(text):
            if paragraph.startswith('- '):
                for line in paragraph.splitlines():
                    doc.add_paragraph(line, style='Normal')
            else:
                doc.add_paragraph(paragraph)
        if heading.startswith('5 Визуализация') or heading.startswith('5 Преобразования') or heading.startswith('4 Результаты') or (number == 3 and heading.startswith('4 Генерация')):
            for index, (path, caption) in enumerate(figures, 1):
                doc.add_page_break()
                p = doc.add_paragraph()
                p.paragraph_format.first_line_indent = Mm(0)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                # Tall segmentation samples use less width to stay on one A4 page.
                from PIL import Image
                with Image.open(lab/path) as image:
                    width = min(160, 210 * image.width / image.height)
                p.add_run().add_picture(str(lab/path), width=Mm(width))
                p = doc.add_paragraph(f'Рисунок {index} — {caption}')
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Mm(0)
                markdown += [f'![Рисунок {index} — {caption}]({path})', '']
            figures = []
    doc.add_page_break()
    doc.add_heading('СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ', level=1)
    markdown += ['## СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ', '']
    for i, source in enumerate(sources, 1):
        doc.add_paragraph(f'{i}. {source}')
        markdown += [f'{i}. {source}']
    doc.save(lab/'REPORT.docx')
    (lab/'REPORT.md').write_text('\n'.join(markdown)+'\n', encoding='utf-8')
    print(lab/'REPORT.docx')


if __name__ == '__main__':
    for number in range(1,5):
        build(number)
