@ECHO OFF
REM Sphinx documentation: make.bat html  (output in docs/build/html)
pushd %~dp0
if "%SPHINXBUILD%" == "" set SPHINXBUILD=sphinx-build
if "%1" == "" goto help
%SPHINXBUILD% -M %1 source build %SPHINXOPTS% %O%
goto end
:help
%SPHINXBUILD% -M help source build %SPHINXOPTS% %O%
:end
popd
