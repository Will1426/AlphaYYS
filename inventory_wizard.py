"""Local file picker or terminal wizard for a PingAnZhi inventory export."""
import argparse
from pathlib import Path
import sqlite3
import sys

from import_inventory import DEFAULT_DB, PUBLIC_DB, import_file


def main(argv=None,input_fn=input,output=print):
    parser=argparse.ArgumentParser(description="从平安志导出的完整 JSON 导入个人御魂库")
    parser.add_argument("export",nargs="?",type=Path)
    parser.add_argument("--choose",action="store_true",help="打开系统文件选择器")
    parser.add_argument("--db",type=Path,default=DEFAULT_DB)
    parser.add_argument("--catalog",type=Path,default=PUBLIC_DB)
    args=parser.parse_args(argv)
    source=args.export
    try:
        if source is None:
            if args.choose:
                import tkinter as tk
                from tkinter import filedialog
                root=tk.Tk()
                root.withdraw()
                try:
                    name=filedialog.askopenfilename(parent=root,title="选择平安志导出的完整 JSON",
                                                    filetypes=[("平安志 JSON","*.json"),("所有文件","*")])
                finally:
                    root.destroy()
            else:
                name=input_fn("把平安志导出的完整 JSON 拖到这里，按回车导入：").strip().strip('"').strip("'")
            if not name:
                output("已取消导入")
                return 0
            source=Path(name)
        report=import_file(source,args.db,args.catalog,allow_unmapped=True)
    except (ValueError,KeyError,IndexError,TypeError,AttributeError,ArithmeticError,OSError,sqlite3.Error) as e:
        output(f"导入失败，请检查导出格式、完整性与目标路径。{e}")
        return 1
    state="已经是最新快照" if report["result"]=="unchanged" else "已导入"
    output(f"{state}，共 {report['hero_instance']} 个式神实例、{report['soul']} 件御魂，写入 {args.db}")
    if not args.catalog.is_file():
        output("公开目录尚未初始化，已保留原始式神与套装编码。初始化目录后可再次导入以补全名称。")
    return 0


if __name__=="__main__":
    sys.exit(main())

