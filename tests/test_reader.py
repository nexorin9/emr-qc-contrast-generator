"""病历读取模块测试"""
import json
import tempfile
import pytest
from pathlib import Path

from src.data.medical_record_reader import (
    MedicalRecord,
    read_records,
    read_records_from_csv,
    read_records_from_excel,
    read_records_from_json,
    classify_record_type,
    load_record_type_config,
    DEFAULT_RECORD_TYPE_KEYWORDS
)


class TestMedicalRecord:
    """测试 MedicalRecord 数据类"""

    def test_creation(self):
        """测试创建病历对象"""
        record = MedicalRecord(
            id="MR001",
            record_type="入院记录",
            content="患者因胸闷入院...",
            admission_date="2024-03-15",
            patient_id="P001",
            department="心内科"
        )

        assert record.id == "MR001"
        assert record.record_type == "入院记录"
        assert record.patient_id == "P001"
        assert record.admission_date == "2024-03-15"

    def test_content_cleaning(self):
        """测试病历内容清洗"""
        # 测试多余空白处理
        record = MedicalRecord(
            id="CLEAN_001",
            record_type="入院记录",
            content="患者   因  胸闷   入院。    \n\n\n体格检查："
        )
        assert "  " not in record.content  # 双空格应被替换
        assert "\n\n\n" not in record.content  # 连续空行应被压缩

        # 测试标准化换行
        record2 = MedicalRecord(
            id="CLEAN_002",
            record_type="病程记录",
            content="第一行\r\n第二行\r第三行\n第四行"
        )
        assert "\r" not in record2.content

    def test_to_dict(self):
        """测试转换为字典"""
        record = MedicalRecord(
            id="DICT_001",
            record_type="病程记录",
            content="今日查房...",
            admission_date="2024-03-16",
            patient_id="P002",
            department="消化内科",
            inferred_type="病程记录"
        )

        d = record.to_dict()
        assert d["id"] == "DICT_001"
        assert d["record_type"] == "病程记录"
        assert d["inferred_type"] == "病程记录"
        assert "content" in d

    def test_repr(self):
        """测试 __repr__"""
        record = MedicalRecord(
            id="REPR_001",
            record_type="入院记录",
            content="很长的内容..." * 50
        )
        repr_str = repr(record)
        assert "REPR_001" in repr_str
        assert "入院记录" in repr_str
        assert "content_len" in repr_str


class TestClassifyRecordType:
    """测试病历类型自动分类"""

    def test_classify_admission_record(self):
        """测试入院记录分类"""
        # 包含入院关键词
        assert classify_record_type("患者因\"反复胸闷气促3年\"入院。入院查体...") == "入院记录"
        assert classify_record_type("初步诊断：冠心病。入院日期：2024-03-15") == "入院记录"
        assert classify_record_type("主诉：腹痛2天，入院时情况...") == "入院记录"

    def test_classify_progress_record(self):
        """测试病程记录分类"""
        assert classify_record_type("病程记录：患者今日胸闷减轻...") == "病程记录"
        assert classify_record_type("今日查房，患者一般情况可...") == "病程记录"
        assert classify_record_type("术后第一天，生命体征平稳...") == "病程记录"
        assert classify_record_type("患者目前情况稳定，继续当前治疗...") == "病程记录"

    def test_classify_discharge_summary(self):
        """测试出院小结分类"""
        assert classify_record_type("出院小结：患者住院期间情况...") == "出院小结"
        assert classify_record_type("出院诊断：冠心病。出院带药：...") == "出院小结"
        assert classify_record_type("出院后注意事项：定期复查...") == "出院小结"

    def test_classify_medical_record_homepage(self):
        """测试病案首页分类"""
        assert classify_record_type("病案首页：主要诊断：I25.1...") == "病案首页"
        assert classify_record_type("DRG分组：F63，其他诊断：...") == "病案首页"

    def test_classify_order_sheet(self):
        """测试医嘱单分类"""
        assert classify_record_type("长期医嘱：内科护理常规...") == "医嘱单"
        assert classify_record_type("临时医嘱：血常规、生化全套...") == "医嘱单"

    def test_classify_surgery_record(self):
        """测试手术记录分类"""
        assert classify_record_type("手术记录：腹腔镜胆囊切除术...") == "手术记录"
        assert classify_record_type("术中情况：麻醉满意，手术过程顺利...") == "手术记录"

    def test_classify_informed_consent(self):
        """测试知情同意书分类"""
        assert classify_record_type("知情同意书：患者及家属理解并同意...") == "知情同意书"
        assert classify_record_type("手术知情同意：已告知患者可能风险...") == "知情同意书"

    def test_classify_empty_text(self):
        """测试空文本"""
        assert classify_record_type("") is None
        assert classify_record_type("   ") is None
        assert classify_record_type(None) is None

    def test_classify_unknown(self):
        """测试无法分类的文本"""
        assert classify_record_type("这是一段普通文本，不包含任何病历类型关键词...") is None

    def test_classify_with_custom_config(self):
        """测试自定义配置"""
        custom_config = {
            "自定义类型": ["关键词ABC", "特殊词XYZ"]
        }
        result = classify_record_type("这是关键词ABC测试文本", custom_config)
        assert result == "自定义类型"


class TestLoadRecordTypeConfig:
    """测试病历类型配置加载"""

    def test_default_config(self):
        """测试默认配置"""
        config = load_record_type_config(None)
        assert "入院记录" in config
        assert "病程记录" in config
        assert isinstance(config["入院记录"], list)

    def test_custom_config_loading(self):
        """测试加载自定义配置"""
        config_content = """
record_type_keywords:
    自定义类型:
        - 关键词1
        - 关键词2
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
            f.write(config_content)
            temp_path = f.name

        try:
            config = load_record_type_config(temp_path)
            assert "自定义类型" in config
            assert "关键词1" in config["自定义类型"]
        finally:
            Path(temp_path).unlink()


class TestReadRecordsFromCSV:
    """测试从 CSV 读取病历"""

    def test_read_basic_csv(self):
        """测试读取基础 CSV"""
        csv_content = """patient_id,admission_date,record_type,content
P001,2024-03-15,入院记录,患者因胸闷入院
P002,2024-03-16,病程记录,今日查房情况稳定"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write(csv_content)
            temp_path = f.name

        try:
            records = read_records_from_csv(temp_path)
            assert len(records) == 2
            assert records[0].patient_id == "P001"
            assert records[0].record_type == "入院记录"
            assert records[1].record_type == "病程记录"
        finally:
            Path(temp_path).unlink()

    def test_read_csv_with_missing_type(self):
        """测试读取缺少类型的 CSV（自动推断）"""
        csv_content = """patient_id,admission_date,content
P001,2024-03-15,患者因\"反复胸闷气促3年\"入院"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write(csv_content)
            temp_path = f.name

        try:
            records = read_records_from_csv(temp_path)
            assert len(records) == 1
            # 应该自动推断为入院记录
            assert records[0].inferred_type == "入院记录"
        finally:
            Path(temp_path).unlink()

    def test_read_csv_with_id_column(self):
        """测试读取有 ID 列的 CSV"""
        csv_content = """id,patient_id,record_type,content
R001,P001,入院记录,患者入院
R002,P002,病程记录,今日查房"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write(csv_content)
            temp_path = f.name

        try:
            records = read_records_from_csv(temp_path)
            assert records[0].id == "R001"
            assert records[1].id == "R002"
        finally:
            Path(temp_path).unlink()

    def test_read_csv_missing_content_raises(self):
        """测试缺少 content 列时抛出异常"""
        csv_content = """id,record_type
R001,入院记录"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write(csv_content)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="缺少必需列.*content"):
                read_records_from_csv(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_read_csv_file_not_found(self):
        """测试文件不存在时抛出异常"""
        with pytest.raises(FileNotFoundError):
            read_records_from_csv("nonexistent_file.csv")


class TestReadRecordsFromJSON:
    """测试从 JSON 读取病历"""

    def test_read_basic_json_list(self):
        """测试读取基础 JSON 数组"""
        json_data = [
            {
                "id": "J001",
                "record_type": "入院记录",
                "content": "患者因胸闷入院",
                "patient_id": "P001"
            },
            {
                "id": "J002",
                "record_type": "病程记录",
                "content": "今日查房",
                "patient_id": "P002"
            }
        ]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(json_data, f)
            temp_path = f.name

        try:
            records = read_records_from_json(temp_path)
            assert len(records) == 2
            assert records[0].id == "J001"
        finally:
            Path(temp_path).unlink()

    def test_read_json_with_records_wrapper(self):
        """测试读取带 records wrapper 的 JSON"""
        json_data = {
            "records": [
                {
                    "id": "J003",
                    "record_type": "出院小结",
                    "content": "出院记录"
                }
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(json_data, f)
            temp_path = f.name

        try:
            records = read_records_from_json(temp_path)
            assert len(records) == 1
            assert records[0].id == "J003"
        finally:
            Path(temp_path).unlink()

    def test_read_json_with_data_wrapper(self):
        """测试读取带 data wrapper 的 JSON"""
        json_data = {
            "data": [
                {"id": "J004", "content": "测试内容"}
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(json_data, f)
            temp_path = f.name

        try:
            records = read_records_from_json(temp_path)
            assert len(records) == 1
        finally:
            Path(temp_path).unlink()


class TestReadRecordsGeneric:
    """测试通用读取接口"""

    def test_auto_select_csv(self):
        """测试自动选择 CSV 格式"""
        csv_content = """id,record_type,content
R001,入院记录,测试内容"""

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write(csv_content)
            temp_path = f.name

        try:
            records = read_records(temp_path)
            assert len(records) == 1
        finally:
            Path(temp_path).unlink()

    def test_auto_select_json(self):
        """测试自动选择 JSON 格式"""
        json_data = [{"id": "R001", "content": "测试"}]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(json_data, f)
            temp_path = f.name

        try:
            records = read_records(temp_path)
            assert len(records) == 1
        finally:
            Path(temp_path).unlink()

    def test_unsupported_format(self):
        """测试不支持的格式"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write("some content")
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="不支持的文件格式"):
                read_records(temp_path)
        finally:
            Path(temp_path).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
